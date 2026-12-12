#!/bin/sh
# Tests frame generation's whole-frame confidence rule.
#
# The rule lives inside metal-bridge.sh's embedded Objective-C, so the Rust test suite cannot
# reach it and the bridge build only proves it compiles. This extracts the function exactly as
# the bridge ships it - no mirror to drift - and links it against the cases that decide whether a
# generated frame is shown at all.
#
#   tools/macos/framegen-rule-test.sh
set -e
bridge="$(cd "$(dirname "$0")" && pwd)/metal-bridge.sh"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

{
    echo '#include <stdio.h>'
    echo '#include <stdint.h>'
    echo 'typedef uint64_t u64;'
    sed -n '/^#define FG_BAD_SHARE_PCT/,/^}$/p' "$bridge"
    sed -n '/^static double fg_half_duration/,/^}$/p' "$bridge"
    cat <<'CASES'

static int failures;
static void expect(int want, u64 sad_bad, u64 edge, u64 total, const char *what)
{
    int got = fg_frame_is_repeat(sad_bad, edge, total);
    if (got != want) {
        printf("FAIL %s: %llu bad, %llu edge of %llu -> repeat %d, wanted %d\n",
               what, (unsigned long long)sad_bad, (unsigned long long)edge,
               (unsigned long long)total, got, want);
        failures++;
    } else {
        printf("ok   %s\n", what);
    }
}

int main(void)
{
    expect(1, 0, 0, 0, "nothing measured repeats rather than inventing a frame");
    expect(0, 0, 0, 1000, "a matched field is interpolated");
    expect(0, 349, 499, 1000, "just under both shares is interpolated");
    expect(1, 350, 0, 1000, "35% unmatched repeats");
    expect(1, 0, 500, 1000, "half the blocks on the search edge repeats");
    expect(1, 900, 900, 1000, "a camera turn repeats");
    expect(0, 1, 1, 4, "a tiny grid with one bad block stays under the share");
    expect(1, 4, 0, 4, "a tiny grid where every block is bad repeats");
    if (fg_half_duration(0.010) != 0.008 ||
        fg_half_duration(0.030) != 0.015 ||
        fg_half_duration(0.050) != 0.025 ||
        fg_half_duration(0.100) != 0.050 ||
        fg_half_duration(0.300) != 0.120) {
        printf("FAIL native cadence should only set the bounded delay between presents\n");
        failures++;
    }
    if (failures) {
        printf("%d case(s) failed\n", failures);
        return 1;
    }
    printf("the frame generation confidence rule holds\n");
    return 0;
}
CASES
} > "$tmp/rule.c"

clang -Wall -Werror -o "$tmp/rule" "$tmp/rule.c"
"$tmp/rule"

[ "${1:-}" = --metal ] || exit 0
{
    printf '%s\n' '#import <Foundation/Foundation.h>' '#import <Metal/Metal.h>' 'typedef uint64_t u64;'
    sed -n '/^#define FG_BAD_SHARE_PCT/,/^static id<MTLComputePipelineState> fg_luma_pipe;/{
        /^static id<MTLComputePipelineState> fg_luma_pipe;/d
        p
    }' "$bridge"
    cat <<'CASES'

struct motion_case {
    uint16_t filtered_x;
    uint16_t source_x;
    uint16_t residual;
    uint16_t source_residual;
    float mask;
    float source_guard;
    uint8_t static_pixel;
};

static int check(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLRenderPipelineState> pipeline,
                 const char *name, uint32_t bad, uint32_t edge, struct motion_case motion, uint8_t expected)
{
    enum { width = 8, sample_x = 4, previous_tap_x = 3 };
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                   width:width height:1 mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> prev = [device newTextureWithDescriptor:desc];
    id<MTLTexture> curr = [device newTextureWithDescriptor:desc];
    id<MTLTexture> output = [device newTextureWithDescriptor:desc];
    desc.pixelFormat = MTLPixelFormatRGBA16Float;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> flow = [device newTextureWithDescriptor:desc];
    id<MTLTexture> raw = [device newTextureWithDescriptor:desc];
    if (!prev || !curr || !output || !flow || !raw) return 1;
    MTLRegion row = MTLRegionMake2D(0, 0, width, 1);
    uint8_t prev_row[width][4], curr_row[width][4];
    uint16_t flow_row[width][4], raw_row[width][4];
    for (int x = 0; x < width; x++) {
        // For a quarter-frame shift, the warped color taps are at columns 3 and 5.
        // The untouched current color differs from either warped tap.
        prev_row[x][0] = prev_row[x][1] = curr_row[x][0] = curr_row[x][1] = 0;
        prev_row[x][2] = motion.static_pixel && x == sample_x ? 153 : 125;
        curr_row[x][2] = x == sample_x + 1 ? 125 : 153;
        prev_row[x][3] = curr_row[x][3] = 255;
        flow_row[x][0] = motion.filtered_x;
        flow_row[x][1] = flow_row[x][3] = 0;
        flow_row[x][2] = motion.residual;
        memcpy(raw_row[x], flow_row[x], sizeof(raw_row[x]));
    }
    raw_row[previous_tap_x][0] = motion.source_x;
    raw_row[previous_tap_x][2] = motion.source_residual;
    [prev replaceRegion:row mipmapLevel:0 withBytes:prev_row bytesPerRow:sizeof(prev_row)];
    [curr replaceRegion:row mipmapLevel:0 withBytes:curr_row bytesPerRow:sizeof(curr_row)];
    [flow replaceRegion:row mipmapLevel:0 withBytes:flow_row bytesPerRow:sizeof(flow_row)];
    [raw replaceRegion:row mipmapLevel:0 withBytes:raw_row bytesPerRow:sizeof(raw_row)];
    const uint32_t counts[] = {100, bad, edge};
    id<MTLBuffer> stats = [device newBufferWithBytes:counts length:sizeof(counts) options:MTLResourceStorageModeShared];
    if (!stats) return 1;
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = output;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
    [enc setRenderPipelineState:pipeline];
    [enc setVertexBuffer:stats offset:0 atIndex:0];
    [enc setFragmentTexture:prev atIndex:0];
    [enc setFragmentTexture:curr atIndex:1];
    [enc setFragmentTexture:flow atIndex:2];
    [enc setFragmentTexture:raw atIndex:3];
    const float cover[] = {1, 1}, tune[] = {motion.mask, motion.source_guard, 0.22f, 0.55f};
    [enc setFragmentBytes:cover length:sizeof(cover) atIndex:0];
    [enc setFragmentBytes:tune length:sizeof(tune) atIndex:1];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "%s: %s\n", name, cb.error.localizedDescription.UTF8String ?: "no GPU result");
        return 1;
    }
    uint8_t result[4];
    [output getBytes:result bytesPerRow:sizeof(result) fromRegion:MTLRegionMake2D(sample_x, 0, 1, 1) mipmapLevel:0];
    printf("%s: %s (red=%u, expected %u)\n", result[2] == expected ? "ok" : "fail", name, result[2], expected);
    return result[2] != expected;
}

// Run both versions on the same odd-sized luma planes, including the last
// partial threadgroup. Compare all half bits and the confidence counters.
static int check_flow(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> original)
{
    enum { w = 37, h = 25, fw = (w + 1) / 2, fh = (h + 1) / 2 };
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.preprocessorMacros = @{@"FG_REUSE": @1};
    NSError *error = nil;
    id<MTLLibrary> reuse = [device newLibraryWithSource:FRAMEGEN_SOURCE options:options error:&error];
    if (!reuse) {
        fprintf(stderr, "flow compile failed: %s\n", error.localizedDescription.UTF8String);
        return 1;
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                               width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> prev = [device newTextureWithDescriptor:d];
    id<MTLTexture> curr = [device newTextureWithDescriptor:d];
    d.width = fw;
    d.height = fh;
    d.pixelFormat = MTLPixelFormatRGBA16Float;
    d.usage = MTLTextureUsageShaderWrite;
    id<MTLTexture> out = [device newTextureWithDescriptor:d];
    id<MTLBuffer> stats = [device newBufferWithLength:3 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    if (!prev || !curr || !out || !stats) return 1;
    uint8_t a[w*h], b[w*h];
    uint16_t pixels[2][fw*fh*4];
    uint32_t counts[2][3];
    for (int i = 0; i < w*h; ++i) a[i] = (uint8_t)(i * i + 17 * i);
    [prev replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:a bytesPerRow:w];
    for (int shift = 0; shift <= 12; ++shift) {
        for (int i = 0; i < w*h; ++i) b[i] = a[(i + shift) % (w*h)];
        [curr replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:b bytesPerRow:w];
        for (int k = 0; k < 2; ++k) {
            id<MTLFunction> fn = [(k ? reuse : original) newFunctionWithName:@"fg_flow_est"];
            if (!fn) return 1;
            id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithFunction:fn error:&error];
            if (!pipe) return 1;
            memset(stats.contents, 0, stats.length);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            [enc setTexture:prev atIndex:0];
            [enc setTexture:curr atIndex:1];
            [enc setTexture:out atIndex:2];
            [enc setBuffer:stats offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((fw+7)/8, (fh+7)/8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return 1;
            [out getBytes:pixels[k] bytesPerRow:fw*8 fromRegion:MTLRegionMake2D(0, 0, fw, fh) mipmapLevel:0];
            memcpy(counts[k], stats.contents, stats.length);
        }
        if (counts[0][0] != fw*fh || memcmp(counts[0], counts[1], sizeof counts[0]) ||
            memcmp(pixels[0], pixels[1], sizeof pixels[0])) {
            fprintf(stderr, "flow mismatch at shift %d\n", shift);
            return 1;
        }
    }
    puts("ok   reused samples preserve motion, residuals and confidence counts");
    return 0;
}

int main(void)
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:FRAMEGEN_SOURCE options:nil error:&error];
        MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [library newFunctionWithName:@"fg_vertex"];
        desc.fragmentFunction = [library newFunctionWithName:@"fg_interp_fragment"];
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        id<MTLRenderPipelineState> pipeline = library ? [device newRenderPipelineStateWithDescriptor:desc error:&error] : nil;
        if (!queue || !pipeline) {
            fprintf(stderr, "%s\n", error.localizedDescription.UTF8String ?: "Metal unavailable");
            return 1;
        }
        int failures = check_flow(device, queue, library);
        struct motion_case legacy = {.mask = 1};
        failures += check(device, queue, pipeline, "clean motion keeps interpolation", 0, 0, legacy, 139);
        failures += check(device, queue, pipeline, "first frame of a cut uses the current image", 35, 0, legacy, 153);
        failures += check(device, queue, pipeline, "first frame of a fast pan uses the current image", 0, 50, legacy, 153);
        failures += check(device, queue, pipeline, "an unmatched block uses the current image", 0, 0,
                          (struct motion_case){.mask = 1, .residual = 0x3c00}, 153);
        failures += check(device, queue, pipeline, "mask off preserves the comparison path", 52, 0,
                          (struct motion_case){0}, 139);
        // 0x3400 is 0.25 in binary16. The legacy check accepts identical filtered
        // vectors and colors even when the unsmoothed match points elsewhere.
        struct motion_case boundary = {.mask = 1, .filtered_x = 0x3400};
        failures += check(device, queue, pipeline, "filtered-only check warps the exposed background", 0, 0, boundary, 125);
        boundary.source_guard = 1;
        failures += check(device, queue, pipeline, "source match rejects the unrelated motion", 0, 0, boundary, 153);
        boundary.source_x = 0x3400;
        failures += check(device, queue, pipeline, "source match preserves a valid translation", 0, 0, boundary, 125);
        boundary.static_pixel = 1;
        failures += check(device, queue, pipeline, "a false translation preserves the matching pixel", 0, 0, boundary, 153);
        boundary.static_pixel = 0;
        boundary.source_residual = 0x3c00;
        failures += check(device, queue, pipeline, "source match rejects a high residual", 0, 0, boundary, 153);
        boundary.filtered_x = 0x3c00;
        failures += check(device, queue, pipeline, "source match falls back outside the frame", 0, 0, boundary, 153);
        return failures != 0;
    }
}
CASES
} > "$tmp/metal.m"
clang -arch x86_64 -fobjc-arc -Wall -Werror -Wno-unused-function -framework Foundation -framework Metal \
    -o "$tmp/metal" "$tmp/metal.m"
"$tmp/metal"
