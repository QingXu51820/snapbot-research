// Exports selected IL2CPP method bodies from an already analyzed Ghidra project.
// Parameters:
//   1. Il2CppDumper script.json
//   2. output directory
//   3. Java regex matched against script.json ScriptMethod names

import java.io.File;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Pattern;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import ghidra.app.cmd.disassemble.DisassembleCommand;
import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.address.AddressSet;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.symbol.Reference;
import ghidra.program.model.symbol.SourceType;

public class ExportIl2CppMethods extends GhidraScript {
    @Override
    public void run() throws Exception {
        String[] args = getScriptArgs();
        if (args.length < 3) {
            throw new IllegalArgumentException(
                "usage: script.json output-directory method-name-regex");
        }

        File scriptJson = new File(args[0]);
        if (!scriptJson.isFile()) {
            throw new IllegalArgumentException("script.json not found: " + scriptJson);
        }
        File outputDir = new File(args[1]);
        if (!outputDir.isDirectory() && !outputDir.mkdirs()) {
            throw new IllegalStateException("cannot create output directory: " + outputDir);
        }
        File bodiesDir = new File(outputDir, "bodies");
        if (!bodiesDir.isDirectory() && !bodiesDir.mkdirs()) {
            throw new IllegalStateException("cannot create bodies directory: " + bodiesDir);
        }

        String patternSource = args[2];
        if (patternSource.startsWith("@")) {
            File patternFile = new File(patternSource.substring(1));
            patternSource = java.nio.file.Files.readString(
                patternFile.toPath(), StandardCharsets.UTF_8).trim();
        }
        Pattern pattern = Pattern.compile(patternSource);
        JsonObject root;
        try (java.io.Reader reader =
                java.nio.file.Files.newBufferedReader(scriptJson.toPath(), StandardCharsets.UTF_8)) {
            root = JsonParser.parseReader(reader).getAsJsonObject();
        }

        JsonArray methods = root.getAsJsonArray("ScriptMethod");
        Map<Long, String> methodNames = new HashMap<>();
        java.util.TreeSet<Long> allMethodAddresses = new java.util.TreeSet<>();
        for (JsonElement element : methods) {
            JsonObject method = element.getAsJsonObject();
            long methodAddress = method.get("Address").getAsLong();
            allMethodAddresses.add(methodAddress);
            methodNames.putIfAbsent(
                methodAddress,
                method.get("Name").getAsString());
        }
        Map<Long, String> metadataNames = new HashMap<>();
        JsonArray metadata = root.getAsJsonArray("ScriptMetadata");
        if (metadata != null) {
            for (JsonElement element : metadata) {
                JsonObject item = element.getAsJsonObject();
                metadataNames.putIfAbsent(
                    item.get("Address").getAsLong(),
                    item.get("Name").getAsString());
            }
        }
        List<JsonObject> selected = new ArrayList<>();
        for (JsonElement element : methods) {
            JsonObject method = element.getAsJsonObject();
            String name = method.get("Name").getAsString();
            if (pattern.matcher(name).find()) {
                selected.add(method);
            }
        }
        selected.sort(Comparator.comparingLong(
            method -> method.get("Address").getAsLong()));
        boolean explicitBodies = args.length >= 4 && "explicit-bodies".equals(args[3]);
        boolean includeAssembly =
            args.length >= 4 && java.util.Arrays.asList(args).contains("assembly");

        DecompInterface decompiler = new DecompInterface();
        decompiler.toggleCCode(true);
        decompiler.toggleSyntaxTree(true);
        decompiler.setSimplificationStyle("decompile");
        if (!decompiler.openProgram(currentProgram)) {
            throw new IllegalStateException(
                "decompiler rejected program: " + decompiler.getLastMessage());
        }

        File indexFile = new File(outputDir, "INDEX.md");
        try (PrintWriter index =
                new PrintWriter(indexFile, StandardCharsets.UTF_8.name())) {
            index.println("# IL2CPP method export");
            index.println();
            index.println("- Program: `" + currentProgram.getName() + "`");
            index.println("- Method regex: `" + pattern.pattern() + "`");
            index.println("- Selected methods: " + selected.size());
            index.println();
            index.println("| Address | Method | Decompile status | Body |");
            index.println("| --- | --- | --- | --- |");

            monitor.initialize(selected.size());
            monitor.setMessage("Decompiling selected IL2CPP methods");
            int sequence = 0;
            for (JsonObject method : selected) {
                sequence++;
                String name = method.get("Name").getAsString();
                String signature = getOptionalString(method, "Signature");
                String typeSignature = getOptionalString(method, "TypeSignature");
                long rva = method.get("Address").getAsLong();
                Address address = currentProgram.getImageBase().add(rva);
                Function function = getFunctionAt(address);
                if (explicitBodies) {
                    Long nextRva = allMethodAddresses.higher(rva);
                    if (nextRva != null && nextRva - rva > 1) {
                        AddressSet body = new AddressSet(
                            address,
                            currentProgram.getImageBase().add(nextRva - 1));
                        DisassembleCommand disassemble =
                            new DisassembleCommand(body, null, false);
                        disassemble.applyTo(currentProgram, monitor);
                        if (function != null) {
                            currentProgram.getFunctionManager().removeFunction(address);
                        }
                        try {
                            function = currentProgram.getFunctionManager().createFunction(
                                name,
                                address,
                                body,
                                SourceType.USER_DEFINED);
                        } catch (ghidra.program.database.function.OverlappingFunctionException ex) {
                            function = currentProgram.getFunctionManager()
                                .getFunctionContaining(address);
                        }
                    }
                }
                if (function == null) {
                    disassemble(address);
                    createFunction(address, null);
                    function = getFunctionAt(address);
                }

                String status;
                String body = "";
                if (function == null) {
                    status = "function not recognized";
                } else {
                    ensureCallTargets(function);
                    DecompileResults result =
                        decompiler.decompileFunction(function, 120, monitor);
                    if (result.decompileCompleted()
                            && result.getDecompiledFunction() != null) {
                        body = addContext(
                            replaceSymbols(
                                result.getDecompiledFunction().getC(),
                                methodNames,
                                metadataNames),
                            name,
                            signature,
                            typeSignature,
                            address,
                            function,
                            includeAssembly);
                        status = "ok";
                    } else {
                        status = "failed: " + result.getErrorMessage();
                    }
                }

                String baseName = String.format(
                    "%04d_%08x_%s",
                    sequence,
                    rva,
                    sanitize(name));
                File bodyFile = new File(bodiesDir, baseName + ".c");
                try (PrintWriter writer =
                        new PrintWriter(bodyFile, StandardCharsets.UTF_8.name())) {
                    writer.print(body);
                }
                index.printf(
                    "| `0x%x` | `%s` | %s | [%s](bodies/%s.c) |%n",
                    rva,
                    escapePipes(name),
                    escapePipes(status),
                    baseName,
                    baseName);
                monitor.incrementProgress(1);
            }
        } finally {
            decompiler.dispose();
        }
        println("Exported " + selected.size() + " methods to " + outputDir);
    }

    private String addContext(
            String decompiled,
            String name,
            String signature,
            String typeSignature,
            Address address,
            Function function,
            boolean includeAssembly) {
        StringBuilder output = new StringBuilder();
        output.append("// Method: ").append(name).append('\n');
        output.append("// Address: ").append(address).append('\n');
        output.append("// Signature: ").append(signature).append('\n');
        output.append("// Type signature: ").append(typeSignature).append('\n');
        output.append("// Entry: ").append(function.getEntryPoint()).append('\n');
        output.append("// Body: ")
            .append(function.getBody().getMinAddress())
            .append(" - ")
            .append(function.getBody().getMaxAddress())
            .append(" (")
            .append(function.getBody().getNumAddresses())
            .append(" addresses)\n");
        output.append("// Called functions:\n");
        Set<String> called = new LinkedHashSet<>();
        for (Function target : function.getCalledFunctions(monitor)) {
            called.add(target.getName(true) + " @ " + target.getEntryPoint());
        }
        for (String target : called) {
            output.append("//   ").append(target).append('\n');
        }
        if (includeAssembly) {
            output.append("// Instructions:\n");
            for (Instruction instruction :
                    currentProgram.getListing().getInstructions(function.getBody(), true)) {
                output.append("//   ")
                    .append(instruction.getAddress())
                    .append("  ")
                    .append(instruction)
                    .append('\n');
            }
        }
        output.append('\n').append(decompiled);
        return output.toString();
    }

    private void ensureCallTargets(Function function) {
        for (Instruction instruction :
                currentProgram.getListing().getInstructions(function.getBody(), true)) {
            if (!"CALL".equals(instruction.getMnemonicString())) {
                continue;
            }
            for (Reference reference : instruction.getReferencesFrom()) {
                if (reference.getReferenceType().isCall()) {
                    ensureCallable(reference.getToAddress(), 0);
                }
            }
            for (int operand = 0; operand < instruction.getNumOperands(); operand++) {
                for (Object object : instruction.getOpObjects(operand)) {
                    if (object instanceof Address) {
                        ensureCallable((Address) object, 0);
                    }
                }
            }
            if (instruction.getNumOperands() > 0) {
                String operandText =
                    instruction.getDefaultOperandRepresentation(0).trim();
                if (operandText.matches("0x[0-9a-fA-F]+")) {
                    try {
                        ensureCallable(
                            currentProgram.getAddressFactory()
                                .getDefaultAddressSpace()
                                .getAddress(operandText),
                            0);
                    } catch (Exception ignored) {
                        // Preserve non-address operands.
                    }
                }
            }
        }
    }

    private void ensureCallable(Address address, int depth) {
        if (depth > 8) {
            return;
        }
        Function function = getFunctionAt(address);
        if (function == null) {
            disassemble(address);
            Instruction first = getInstructionAt(address);
            if (first == null) {
                return;
            }
            if ("JMP".equals(first.getMnemonicString())) {
                long length = first.getLength();
                AddressSet thunkBody =
                    new AddressSet(address, address.add(length - 1));
                Address[] targets = first.getFlows();
                if (targets.length == 1) {
                    ensureCallable(targets[0], depth + 1);
                }
                Function thunked = targets.length == 1
                    ? getFunctionAt(targets[0])
                    : null;
                try {
                    if (thunked != null) {
                        currentProgram.getFunctionManager().createThunkFunction(
                            "il2cpp_thunk_" + address,
                            null,
                            address,
                            thunkBody,
                            thunked,
                            SourceType.USER_DEFINED);
                    } else {
                        currentProgram.getFunctionManager().createFunction(
                            "il2cpp_thunk_" + address,
                            address,
                            thunkBody,
                            SourceType.USER_DEFINED);
                    }
                } catch (Exception ignored) {
                    // A neighboring function may already own the address.
                }
                return;
            }
            createFunction(address, null);
            function = getFunctionAt(address);
        }
        if (function != null) {
            function.setInline(false);
            function.setNoReturn(false);
            Instruction first = getInstructionAt(function.getEntryPoint());
            if (first != null && "JMP".equals(first.getMnemonicString())) {
                Address[] targets = first.getFlows();
                if (targets.length == 1) {
                    ensureCallable(targets[0], depth + 1);
                    Function thunked = getFunctionAt(targets[0]);
                    if (thunked != null && !function.isThunk()) {
                        AddressSet thunkBody = new AddressSet(function.getBody());
                        try {
                            currentProgram.getFunctionManager().removeFunction(address);
                            currentProgram.getFunctionManager().createThunkFunction(
                                "il2cpp_thunk_" + address,
                                null,
                                address,
                                thunkBody,
                                thunked,
                                SourceType.USER_DEFINED);
                        } catch (Exception ignored) {
                            // Keep the existing function if conversion is not possible.
                        }
                    }
                }
            }
        }
    }

    private static String getOptionalString(JsonObject object, String field) {
        JsonElement value = object.get(field);
        return value == null || value.isJsonNull() ? "" : value.getAsString();
    }

    private String replaceSymbols(
            String code,
            Map<Long, String> methodNames,
            Map<Long, String> metadataNames) {
        try {
            java.util.regex.Matcher matcher =
                Pattern.compile("(?:func_|FUN_)([0-9a-fA-F]+)").matcher(code);
            StringBuffer out = new StringBuffer();
            while (matcher.find()) {
                String replacement = resolveName(
                    matcher.group(1), methodNames, "func");
                matcher.appendReplacement(out, java.util.regex.Matcher.quoteReplacement(replacement));
            }
            matcher.appendTail(out);
            code = out.toString();

            matcher = Pattern.compile("(?:_?DAT_)([0-9a-fA-F]+)").matcher(code);
            out = new StringBuffer();
            while (matcher.find()) {
                String replacement = resolveName(
                    matcher.group(1), metadataNames, "data");
                matcher.appendReplacement(out, java.util.regex.Matcher.quoteReplacement(replacement));
            }
            matcher.appendTail(out);
            return out.toString();
        } catch (RuntimeException error) {
            return code + "\n// Symbol replacement failed: " + error + "\n";
        }
    }

    private String resolveName(
            String hexadecimalAddress,
            Map<Long, String> names,
            String fallbackPrefix) {
        try {
            long absolute = Long.parseUnsignedLong(hexadecimalAddress, 16);
            long imageBase = currentProgram.getImageBase().getUnsignedOffset();
            long rva = absolute - imageBase;
            String name = names.get(rva);
            if (name != null) {
                return "c_" + sanitize(name);
            }
        } catch (NumberFormatException ignored) {
            // Preserve unresolved addresses below.
        }
        return fallbackPrefix + "_" + hexadecimalAddress;
    }

    private static String sanitize(String name) {
        String sanitized = name.replaceAll("[^A-Za-z0-9._-]+", "_");
        if (sanitized.length() > 150) {
            sanitized = sanitized.substring(0, 150);
        }
        return sanitized;
    }

    private static String escapePipes(String value) {
        return value.replace("|", "\\|").replace("\n", " ");
    }
}
