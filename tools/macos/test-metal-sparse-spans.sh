#!/bin/sh
# Verify shared-heap sparse-buffer mapping and same-submission alias coherence.
# Run under Rosetta with the public macOS 26+ Metal SDK. Uses synthetic bytes.
set -eu
mode="${1:-all}"
case "$mode" in
    all|alias|arena|device|classic|views) ;;
    *) printf 'Usage: %s [all|alias|arena|device|classic|views]\n' "$0" >&2; exit 2 ;;
esac
if [ "$(sw_vers -productVersion | cut -d. -f1)" -lt 26 ]; then
    printf 'This probe requires macOS 26 or later.\n' >&2
    exit 2
fi
scratch="$(mktemp -d "${TMPDIR:-/tmp}/victory-metal-sparse.XXXXXX")"
trap 'rm -rf "$scratch"' EXIT
cat > "$scratch/probe.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdio.h>
#include <string.h>

static bool check_bytes(id<MTLBuffer> buffer, NSUInteger offset, NSUInteger length, uint8_t expected) {
    const uint8_t *bytes = (const uint8_t *)buffer.contents + offset;
    for (NSUInteger i = 0; i < length; i++) {
        if (bytes[i] != expected) {
            printf("readback at %lu: expected 0x%02x, got 0x%02x\n", offset + i, expected, bytes[i]);
            return false;
        }
    }
    return true;
}

static void map_pages(id<MTL4CommandQueue> queue, id<MTLBuffer> view, id<MTLHeap> a, id<MTLHeap> b,
                      NSUInteger tile, bool reverse, bool remap) {
    if (remap) {
        const MTL4UpdateSparseBufferMappingOperation unmap = {
            MTLSparseTextureMappingModeUnmap, NSMakeRange(tile, 2), 0
        };
        [queue updateBufferMappings:view heap:nil operations:&unmap count:1];
    }
    const MTL4UpdateSparseBufferMappingOperation mapA = {
        MTLSparseTextureMappingModeMap, NSMakeRange(tile + (reverse ? 1 : 0), 1), 2
    };
    const MTL4UpdateSparseBufferMappingOperation mapB = {
        MTLSparseTextureMappingModeMap, NSMakeRange(tile + (reverse ? 0 : 1), 1), 1
    };
    [queue updateBufferMappings:view heap:a operations:&mapA count:1];
    [queue updateBufferMappings:view heap:b operations:&mapB count:1];
}

static bool map_cpu_page(mach_vm_address_t address, NSUInteger bytes, id<MTLBuffer> backing) {
    mach_vm_address_t original = (mach_vm_address_t)backing.contents;
    if (original % vm_page_size != 0) return false;
    mach_vm_address_t mapped = address;
    vm_prot_t current = 0, maximum = 0;
    kern_return_t kr = mach_vm_remap(mach_task_self(), &mapped, bytes, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
        mach_task_self(), original, false, &current, &maximum, VM_INHERIT_NONE);
    return kr == KERN_SUCCESS && mapped == address
        && (current & (VM_PROT_READ | VM_PROT_WRITE)) == (VM_PROT_READ | VM_PROT_WRITE);
}

static bool buffer_views(id<MTLBuffer> buffer, NSUInteger offset, const char *name) {
    const MTLResourceOptions options = (buffer.hazardTrackingMode << MTLResourceHazardTrackingModeShift)
        | (buffer.storageMode << MTLResourceStorageModeShift);
    const NSUInteger row = 256;
    MTLTextureDescriptor *typed = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatR32Uint
        width:128 resourceOptions:options usage:MTLTextureUsageShaderRead];
    id<MTLTexture> typedView = [buffer newTextureWithDescriptor:typed offset:offset bytesPerRow:2 * row];
    MTLTextureDescriptor *linear = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
        width:64 height:2 mipmapped:NO];
    linear.storageMode = buffer.storageMode;
    linear.hazardTrackingMode = buffer.hazardTrackingMode;
    linear.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> linearView = [buffer newTextureWithDescriptor:linear offset:offset bytesPerRow:row];
    printf("%s: typed texture=%d, linear texture=%d\n", name, typedView != nil, linearView != nil);
    return typedView && linearView;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        bool arena = argc == 2 && !strcmp(argv[1], "arena");
        const MTLSparsePageSize page = MTLSparsePageSize64;
        const NSUInteger tile = [device sparseTileSizeInBytesForSparsePageSize:page];
        const MTLResourceOptions shared = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        const MTLResourceOptions gpuOnly = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
        printf("GPU=%s, requested page=64 KiB, bytes=%lu\n", device.name.UTF8String, tile);
        fflush(stdout);
        if (tile != 65536) return 2;
        MTLHeapDescriptor *desc = [MTLHeapDescriptor new];
        desc.storageMode = MTLStorageModeShared;
        desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        desc.type = MTLHeapTypePlacement;
        desc.size = 4 * tile;
        desc.maxCompatiblePlacementSparsePageSize = page;
        id<MTLHeap> first = [device newHeapWithDescriptor:desc];
        id<MTLHeap> second = [device newHeapWithDescriptor:desc];
        printf("shared placement heaps accepted=%d\n", first && second);
        fflush(stdout);
        if (!first || !second) return 3;
        id<MTLBuffer> canonicalA = [first newBufferWithLength:tile options:shared offset:2 * tile];
        id<MTLBuffer> canonicalB = [second newBufferWithLength:tile options:shared offset:tile];
        const NSUInteger arenaSize = 4ull << 30;
        if (arena && device.maxBufferLength < arenaSize) return 4;
        const NSUInteger virtualBase = arena ? (2ull << 30) : 0;
        id<MTLBuffer> sparse = [device newBufferWithLength:(arena ? arenaSize : 2 * tile)
                                                  options:gpuOnly placementSparsePageSize:page];
        printf("CPU-readable canonical buffers=%d, sparse alias accepted=%d\n",
               canonicalA && canonicalB && canonicalA.contents && canonicalB.contents, sparse != nil);
        fflush(stdout);
        if (!canonicalA || !canonicalB || !canonicalA.contents || !canonicalB.contents || !sparse) return 4;
        mach_vm_address_t cpuRange = 0;
        if (arena) {
            // As in XMem, the CPU sees contiguous aliases of separate Metal allocation pages.
            if (mach_vm_allocate(mach_task_self(), &cpuRange, 2 * tile, VM_FLAGS_ANYWHERE) != KERN_SUCCESS
                || !map_cpu_page(cpuRange, tile, canonicalB) || !map_cpu_page(cpuRange + tile, tile, canonicalA)) return 19;
            memset((void *)cpuRange, 0x62, tile);
            memset((void *)(cpuRange + tile), 0x41, tile);
        } else {
            memset(canonicalA.contents, 0x41, tile);
            memset(canonicalB.contents, 0x62, tile);
        }
        id<MTLBuffer> source = [device newBufferWithLength:2 * tile options:shared];
        id<MTLBuffer> check = [device newBufferWithLength:(arena ? 6 : 4) * tile options:shared];
        if (!source || !check) return 5;
        memset(source.contents, 0x35, tile);
        memset((uint8_t *)source.contents + tile, 0x7d, tile);

        id<MTL4CommandQueue> mappingQueue = [device newMTL4CommandQueue];
        id<MTLCommandQueue> classicQueue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLResidencySet> resident = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        id<MTLSharedEvent> ready = [device newSharedEvent];
        if (!mappingQueue || !classicQueue || !resident || !ready) return 6;
        [resident addAllocation:first];
        [resident addAllocation:second];
        [resident addAllocation:sparse];
        [resident commit];
        [mappingQueue addResidencySet:resident];
        [classicQueue addResidencySet:resident];
        map_pages(mappingQueue, sparse, first, second, virtualBase / tile, true, false);
        [mappingQueue signalEvent:ready value:1];
        if (!arena && ![ready waitUntilSignaledValue:1 timeoutMS:2000]) return 7;
        printf("physical heap bytes=%lu, sparse view allocation bytes=%lu\n",
               first.allocatedSize + second.allocatedSize, sparse.allocatedSize);

        if (argc == 2 && !strcmp(argv[1], "views")) {
            bool control = buffer_views(canonicalA, 0, "shared placement buffer");
            buffer_views(sparse, 0, "single mapped sparse page");
            buffer_views(sparse, tile - 256, "two mapped sparse pages");
            return control ? 0 : 22;
        }

        if (argc == 2 && (!strcmp(argv[1], "alias") || !strcmp(argv[1], "device"))) {
            const MTL4VisibilityOptions visibility = !strcmp(argv[1], "alias")
                ? MTL4VisibilityOptionResourceAlias : MTL4VisibilityOptionDevice;
            [resident addAllocation:source];
            [resident addAllocation:check];
            [resident commit];
            id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
            id<MTL4CommandBuffer> submit = [device newCommandBuffer];
            if (!allocator || !submit) return 11;
            [submit beginCommandBufferWithAllocator:allocator];
            id<MTL4ComputeCommandEncoder> pass = [submit computeCommandEncoder];
            [pass copyFromBuffer:sparse sourceOffset:0 toBuffer:check destinationOffset:0 size:2 * tile];
            [pass copyFromBuffer:source sourceOffset:0 toBuffer:canonicalA destinationOffset:0 size:tile];
            [pass barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:visibility];
            [pass copyFromBuffer:sparse sourceOffset:tile toBuffer:check destinationOffset:2 * tile size:tile];
            [pass copyFromBuffer:source sourceOffset:tile toBuffer:sparse destinationOffset:0 size:tile];
            [pass barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:visibility];
            [pass copyFromBuffer:canonicalB sourceOffset:0 toBuffer:check destinationOffset:3 * tile size:tile];
            [pass endEncoding];
            [submit endCommandBuffer];
            id<MTL4CommandBuffer> list[] = { submit };
            [mappingQueue commit:list count:1];
            [mappingQueue signalEvent:ready value:2];
            if (![ready waitUntilSignaledValue:2 timeoutMS:3000]) return 12;
            bool firstPage = check_bytes(check, 0, tile, 0x62);
            bool secondPage = check_bytes(check, tile, tile, 0x41);
            bool gpuToAlias = check_bytes(check, 2 * tile, tile, 0x35);
            bool aliasToGpu = check_bytes(check, 3 * tile, tile, 0x7d);
            printf("Metal 4 %s visibility: both heap pages=%d, canonical GPU write to sparse read=%d, sparse GPU write to canonical read=%d\n",
                   argv[1], firstPage && secondPage, gpuToAlias, aliasToGpu);
            if (!(firstPage && secondPage && gpuToAlias && aliasToGpu)) return 13;

            MTLGPUAddress previousAddress = sparse.gpuAddress;
            map_pages(mappingQueue, sparse, first, second, 0, false, true);
            // Submit on the same queue as the remap so the new work sees its page mappings.
            id<MTL4CommandAllocator> remapAllocator = [device newCommandAllocator];
            id<MTL4CommandBuffer> afterRemap = [device newCommandBuffer];
            if (!remapAllocator || !afterRemap) return 14;
            [afterRemap beginCommandBufferWithAllocator:remapAllocator];
            pass = [afterRemap computeCommandEncoder];
            [pass copyFromBuffer:sparse sourceOffset:0 toBuffer:check destinationOffset:0 size:2 * tile];
            [pass endEncoding];
            [afterRemap endCommandBuffer];
            id<MTL4CommandBuffer> remapList[] = { afterRemap };
            [mappingQueue commit:remapList count:1];
            [mappingQueue signalEvent:ready value:3];
            if (![ready waitUntilSignaledValue:3 timeoutMS:3000]) return 15;
            if (!check_bytes(check, 0, tile, 0x35) || !check_bytes(check, tile, tile, 0x7d)
                || sparse.gpuAddress != previousAddress) return 16;
            printf("remap kept the GPU address and preserved both physical pages\n");
            return 0;
        }

        id<MTLCommandBuffer> submit = [classicQueue commandBuffer];
        if (arena) [submit encodeWaitForEvent:ready value:1];
        id<MTLFence> written = [device newFence];
        id<MTLFence> aliasWritten = [device newFence];
        id<MTLBlitCommandEncoder> pass = [submit blitCommandEncoder];
        [pass copyFromBuffer:sparse sourceOffset:virtualBase toBuffer:check destinationOffset:0 size:2 * tile];
        [pass copyFromBuffer:source sourceOffset:0 toBuffer:(arena ? sparse : canonicalA)
           destinationOffset:(arena ? virtualBase + tile : 0) size:tile];
        [pass updateFence:written];
        [pass endEncoding];
        pass = [submit blitCommandEncoder];
        [pass waitForFence:written];
        [pass copyFromBuffer:sparse sourceOffset:virtualBase + tile toBuffer:check destinationOffset:2 * tile size:tile];
        [pass copyFromBuffer:source sourceOffset:tile toBuffer:sparse destinationOffset:virtualBase size:tile];
        [pass updateFence:aliasWritten];
        [pass endEncoding];
        pass = [submit blitCommandEncoder];
        [pass waitForFence:aliasWritten];
        [pass copyFromBuffer:(arena ? sparse : canonicalB) sourceOffset:virtualBase
                    toBuffer:check destinationOffset:3 * tile size:tile];
        [pass endEncoding];
        if (arena) [submit encodeSignalEvent:ready value:2];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [submit addCompletedHandler:^(id<MTLCommandBuffer> unused) { dispatch_semaphore_signal(done); }];
        [submit commit];
        if (arena) {
            // Connect the classic render queue and the Metal 4 mapping queue on the GPU timeline.
            // The CPU waits only to read back the final result, not to sequence the remap.
            MTLGPUAddress address = sparse.gpuAddress;
            [mappingQueue waitForEvent:ready value:2];
            map_pages(mappingQueue, sparse, first, second, virtualBase / tile, false, true);
            [mappingQueue signalEvent:ready value:3];
            id<MTLCommandBuffer> afterRemap = [classicQueue commandBuffer];
            [afterRemap encodeWaitForEvent:ready value:3];
            pass = [afterRemap blitCommandEncoder];
            [pass copyFromBuffer:sparse sourceOffset:virtualBase toBuffer:check destinationOffset:4 * tile size:2 * tile];
            [pass endEncoding];
            [afterRemap encodeSignalEvent:ready value:4];
            [afterRemap commit];
            if (![ready waitUntilSignaledValue:4 timeoutMS:3000] || sparse.gpuAddress != address
                || !check_bytes(check, 4 * tile, tile, 0x35) || !check_bytes(check, 5 * tile, tile, 0x7d)) return 18;
            printf("classic work saw the reordered pages at the same GPU address using GPU events\n");
        }
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC))) return 8;
        if (submit.status != MTLCommandBufferStatusCompleted) {
            printf("GPU status=%lu, error=%s\n", (unsigned long)submit.status, submit.error.localizedDescription.UTF8String);
            return 9;
        }
        bool firstPage = check_bytes(check, 0, tile, 0x62);
        bool secondPage = check_bytes(check, tile, tile, 0x41);
        bool cpuToGpu = firstPage && secondPage;
        bool gpuToAlias = check_bytes(check, 2 * tile, tile, 0x35);
        bool aliasToGpu = check_bytes(check, 3 * tile, tile, 0x7d);
        if (arena) {
            bool sharedWritesVisible = ((const uint8_t *)canonicalA.contents)[0] == 0x35
                && ((const uint8_t *)canonicalB.contents)[0] == 0x7d
                && ((const uint8_t *)cpuRange)[0] == 0x7d && ((const uint8_t *)(cpuRange + tile))[0] == 0x35;
            mach_vm_deallocate(mach_task_self(), cpuRange, 2 * tile);
            printf("4 GiB sparse arena with classic commands: both pages=%d, same-submission writes=%d, Mach aliases coherent after completion=%d\n",
                   cpuToGpu, gpuToAlias && aliasToGpu, sharedWritesVisible);
            return cpuToGpu && gpuToAlias && aliasToGpu && sharedWritesVisible ? 0 : 17;
        }
        printf("non-adjacent shared heaps=%d, canonical GPU write visible through sparse alias=%d, alias GPU write visible through canonical buffer=%d\n",
               cpuToGpu, gpuToAlias, aliasToGpu);
        return cpuToGpu && gpuToAlias && aliasToGpu ? 0 : 10;
    }
}
OBJC
xcrun clang -arch x86_64 -fobjc-arc -O2 -Wall -framework Foundation -framework Metal     "$scratch/probe.m" -o "$scratch/probe"
if [ "$mode" = all ]; then
    arch -x86_64 "$scratch/probe" alias
    arch -x86_64 "$scratch/probe" arena
else
    arch -x86_64 "$scratch/probe" "$mode"
fi
