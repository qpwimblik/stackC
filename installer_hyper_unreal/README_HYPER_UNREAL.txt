HyperUnreal v3.0.0 — UE5 Compatibility Edition (AMD & NVIDIA, x64)
===================================================================

New in v3.0.0
-------------
- Multi-source UE5 discovery: Epic Launcher LauncherInstalled.dat, HKCU GitHub
  source-built GUIDs, HKLM Registry, and drives C:\..G:\
- .uproject EngineAssociation resolver + UE 5.0-5.5+ version gating
- vswhere.exe Visual Studio 2022 / MSVC & Windows 10/11 SDK verification
- Non-destructive BuildConfiguration.xml sibling preservation (<Horde>, <XGE>,
  <FASTBuild>, <SourceFileWorkingSet>) & section-aware INI merging
- Compile-ready HyperUnrealBoost v3.0 Plugin (13 files):
  * MSVC _umul128 + clang-cl compatible HyperUnrealMath.h
  * Real IModuleInterface + AddShaderSourceDirectoryMapping(/Plugin/HyperUnrealBoost)
  * Blueprint Function Library (UHyperUnrealBPLibrary)
  * One-command `hyper_unreal install-plugin <project_dir>`
- Turnkey `export-uat` (RunUAT.bat BuildCookRun), `zen-tune` (DDC relocation),
  and `audit-vcs [--init]` (Git LFS / .gitignore & pre-cook hygiene)

Install Modes
-------------
  Per-machine (default, Admin): msiexec /i hyper_unreal.msi
  Per-user (no Admin required): msiexec /i hyper_unreal.msi ALLUSERS=2 MSIINSTALLPERUSER=1

License: MIT (part of the stackC project)
