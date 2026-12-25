HyperDOS 4+ Workstation (x64) — Quick Start Guide
====================================================

Installed Components:
  - hyperdos4.exe              64-bit Win32 GUI DOSBox-class workstation (8086 -> Pentium III + 3dfx)
  - zpt_studio.exe             64-bit Win32 GUI .ZPT Studio (drag-drop pack, inspect, verify & unpack)
  - zpt_tool.exe               Dedicated .zpt collection CLI archiver, verifier & CoW packager
  - hyperdos4.cfg              Reference configuration template
  - HYPERDOS4_EXPERT_GUIDE.pdf Full 8-page technical reference manual

Per-User Config & Saves (Windows UAC Safe):
  When installed inside C:\Program Files\HyperDOS 4+, your customized config and Copy-on-Write
  (.zpt.cow) save overlays are stored cleanly inside:
      %APPDATA%\HyperDOS4\hyperdos4.cfg
      %APPDATA%\HyperDOS4\cow\

Essential Controls & Shortcuts:
  - F11 or ALT+ENTER : Toggle borderless full screen (set fullscreen = true in cfg to auto-start)
  - [JOYPAD] Button  : Live XInput / USB gamepad auto-mapper & key rebinding overlay
  - Drag-and-Drop    : Drop any DOS game folder, .EXE, .COM, .BAT, or .ZPT directly onto the window
  - ZPT Double-Click : Double-click any .zpt collection in Windows Explorer to mount & play

Built-In Prompt Commands:
  MOUNT C C:\MyDosGames          Link host folder as DOS C: drive
  UNMOUNT D / IMGMOUNT E cd.iso  Manage mounted drives & CD/floppy images
  ZPTMOUNT D C:\Packs\game.zpt   Mount deduplicated .ZPT archive with CoW save overlay
  BEAST [SETUP|STATUS|SHELL|RUN] Protected-mode DOOM / DOS/4GW / LE / 3dfx game engine
  COMPAT [LIST|AUTO|AUDIT|doom]  SAT-solve CPU/RAM/SoundBlaster/GUS/CD/Video across all eras
  VPC [LIST|INFO|SET|SOLVE]      18 adaptable eXoDOS Virtual PC hardware archetypes (32-var HyperSAT)
  EXODOS [IMPORT|AUDIT|LEDGER]   Import eXoDOS .conf/XML/multi-disc collections & self-healing ledger
  HEAL [LAST|TEST <symptom>]     S^3 Glome failure diagnosis & automatic Virtual PC repair
  AUDIT [dir] / SCAN [dir]       Fingerprint 1980s (XT/CGA/EXEPACK), Early-90s (EGA/RT200/GUS) & Mid/Late-90s games
  DIR[/W/B/S] MD RD DEL COPY XCOPY REN MOVE ATTRIB TREE FIND SORT FC SET PATH SETVER LOADFIX
  VIDEO hercules|cga|tandy|ega|mode13h|modex|vga|vesa_vbe|3dfx_voodoo
  CRT [STATUS|PRESET|GAMUT|VIBRANCE|HALATION|MASK|DETAIL|COMPOSITE|VOODOO22|DEMO]
  ARCADE / 3DFX / VBE            Run interactive Mode 13h sprite demo, 3dfx Voodoo2, or VBE showcase
  CPU 8086|286|386|486|pentium|pentium3
  JOYPAD PRESET arcade|fps|platformer|rpg
  FULLSCREEN [on|off|auto on|scale aspect|fill|integer]
  GAMES                          Scan mounted drives for .COM, .EXE, and .BAT executables
  HELP                           Open command quick reference
