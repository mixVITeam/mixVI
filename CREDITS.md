# Credits

- Marvisak and the [VIctory contributors](https://github.com/Marvisak/VIctory) developed the original runtime.
- pragyaangaur and the [VIctory for macOS contributors](https://github.com/pragyaangaur/VIctory-macOS) developed the macOS port. The work also draws on [Halfwave](https://github.com/halfwave50/VIctory-macOS-halfwave50), [0xjohnnydev's fork](https://github.com/0xjohnnydev/VIctory-macOS-halfwave50), and ViMac for Apple Silicon and native Metal work.
- larp contributors developed the streamed-texture handles, stream pager, shader lane pairs, rain fix, and DirectStorage store incorporated from the GIMZZY build of 5 December 2026. The upstream code is GPL-3.0-or-later.
- sahib453 and the [WinMac contributors](https://github.com/sahib453/WinMac) developed the placed-view padding fix that MIXVI uses to deduplicate descriptor shapes. [Upstream change](https://github.com/sahib453/WinMac/commit/e405bf250e9b1801ea945bec1f7d2eec72934ee9)
- Horia73 and the [macbox-gdk contributors](https://github.com/srt54558/macbox-gdk) contributed Metal fixes including deferred creation of writable depth copies. [Upstream change](https://github.com/srt54558/macbox-gdk/commit/2df13f8b1e9e3b2cfdd60f51da5678ef0ed98907)
- Stefa008 fixed retained CPU staging memory in the texture streamer and added separate reporting for loaded and streamed handles (PR #132).
- The broader VIctory work includes contributions from hyphennn, Belobug, DexNom, myokex, avatarmanz, 64bitMango, darkworldhm, trustno1-coder, and paveledits (ScarlettMac).
- CodeWeavers and the Wine contributors maintain the CrossOver Wine source used by setup. SDL contributors provide the controller library.

See the attribution in source comments and commit messages for individual ports. The project licence is [GPL-3.0](LICENSE).
