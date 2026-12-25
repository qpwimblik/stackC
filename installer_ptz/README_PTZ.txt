PTZ ARCHIVER 2.0 (.ptz) - Quick Start Guide
===========================================

PTZ Archiver is a 64-bit, zero-dependency, everyday high-ratio file & folder
archiver powered by the PTZ2 solid-block engine:

- Content-Aware Solid Blocks: Groups Code/Text, Executables, BMP Images, and
  Binary Data into solid blocks up to 4 MB so cross-file patterns compress far
  tighter than standard per-file ZIP.
- Bijective Pre-Filters: BCJ-x86+Jcc (executables), Paeth-BMP & Poly4-BMP
  (24/32-bit images), StrideDelta 2/4/8 (structured records), and Poly4-Delta.
- 9 Adaptive Engines: Stored, LZSS, CRN1/O1R1 rANS, PTZ-LZ2 (4 MB window +
  repeat offsets), SA-IS PTZ-BWT (linear suffix sort + MTF + adaptive range
  coder), and PTZ-CM (5-model logistic context mixing + hash-match predictor).
- Cryptographic Integrity: Whole-file SHA-256 deduplication, per-block &
  per-file SHA-256 verification, and a 256-bit full-archive seal.

1. WINDOWS SHELL INTEGRATION
   - Right-click any file(s), folder, or folder background -> PTZ Archiver (.ptz)
       * Compress to .ptz (Instant / Max Ratio)
       * Compress with PTZ Archiver...
   - Right-click -> Send to -> Compressed (.ptz) folder
   - Right-click any .ptz archive:
       * Extract All...  (Windows-style wizard dialog)
       * PTZ Archiver (.ptz) -> Extract Here / Extract to Archive Folder / Verify

2. DESKTOP GUI (ptz_gui.exe)
   - Drag and drop files/folders anywhere onto the window (or click the drop zone).
   - Select Fast / Balanced / Ultra / Max and click COMPRESS TO .PTZ.
   - Double-click any file inside Open / Extract to unpack it immediately.
   - Press F11 or Alt+Enter for fullscreen, Ctrl+O to open, Delete to unstage.

3. COMMAND LINE (ptz.exe) - Added to System PATH by default
   ptz a <archive.ptz> <files_or_dirs...> [--level fast|balanced|ultra|max]
   ptz x <archive.ptz> [out_dir] [--filter <entry_rel_path>]
   ptz l <archive.ptz>
   ptz t <archive.ptz>
   ptz bench <file_or_dir>
