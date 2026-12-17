# Marvel Snap IL2CPP rule recovery

These scripts are read-only analysis helpers for the locally installed Marvel
Snap client. They do not modify the game installation, contact the game server,
or bypass validation.

## Inputs

Run Il2CppDumper against the installed files and keep its `output` directory:

- `Dump.cs`
- `script.json`
- `stringliteral.json`
- `il2cpp.h`

The generated `script.json` supplies method addresses and metadata names.

## Ghidra export

`ExportIl2CppMethods.java` takes:

1. Il2CppDumper `script.json`
2. output directory
3. a Java regex for `ScriptMethod` names, or `@path/to/regex.txt`
4. optional `explicit-bodies`
5. optional `assembly`

Examples:

```powershell
$g = '<ghidra>\support\analyzeHeadless.bat'
$project = '<project-parent>'
$dump = '<il2cpp-dumper-output>'

& $g $project MarvelSnap -process GameAssembly.dll -noanalysis `
  -scriptPath '<repo>\tools\ghidra' `
  -postScript ExportIl2CppMethods.java `
  (Join-Path $dump 'script.json') `
  (Join-Path $dump 'output\behaviors') `
  '@<repo>\tools\ghidra\all-behavior-methods.regex' `
  explicit-bodies assembly
```

The exporter writes one pseudo-C file per method plus an `INDEX.md` manifest.
It substitutes IL2CPP metadata names into call sites when available.

`DumpAddresses.java` prints raw x86-64 instructions at absolute addresses. Use it
to cross-check methods where Ghidra incorrectly treats an IL2CPP write-barrier
thunk as a branch and removes apparently unreachable blocks.

`core-game-helpers.regex` exports the native card creation, zone movement,
random-card pool, and post-move resolution helpers used to validate location
rules against client version `58.15.1`. The resulting pseudo-C is retained in
`data/client/native-core-58.15.1/game-helpers/`.

## Client model

- `CardBehaviorDef.Abilities` is the authoritative per-card rule container.
- `CardBehaviorDefList.Create<Card>()` maps a card definition to its behavior
  class.
- `*Behavior.<>cctor` builds trigger/ongoing ability definitions.
- `TriggerAbilityDef` combines a trigger type, action, condition and lifetime.
- `OngoingAbilityDef` combines an ongoing action, condition, priority and
  lifetime.
- Selector classes resolve random, lowest, highest, positional and ownership
  targets. This confirms that ordinary card effects do not require an
  additional player choice beyond movement.

Use SnapComplete only for catalogue membership, release gates, English display
text, and Meta statistics. Recover executable behavior from the client and keep
the source client version/hash with every translated rule.
