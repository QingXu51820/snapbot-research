// Prints raw disassembly at absolute addresses without requiring full-program analysis.
// Parameters:
//   1. output file
//   2. comma-separated hex addresses, or @path to a file with one address per line

import java.io.File;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.Function;

public class DumpAddresses extends GhidraScript {
    @Override
    public void run() throws Exception {
        String[] args = getScriptArgs();
        if (args.length < 2) {
            throw new IllegalArgumentException("usage: output-file address[,address...]");
        }

        List<String> addresses = new ArrayList<>();
        if (args[1].startsWith("@")) {
            addresses.addAll(Files.readAllLines(
                new File(args[1].substring(1)).toPath(), StandardCharsets.UTF_8));
        } else {
            addresses.addAll(java.util.Arrays.asList(args[1].split(",")));
        }

        try (PrintWriter writer =
                new PrintWriter(new File(args[0]), StandardCharsets.UTF_8.name())) {
            for (String rawAddress : addresses) {
                String trimmed = rawAddress.trim();
                if (trimmed.isEmpty()) {
                    continue;
                }
                Address address = currentProgram.getAddressFactory()
                    .getDefaultAddressSpace()
                    .getAddress(trimmed);
                disassemble(address);
                writer.println("## " + address);
                Function function = getFunctionAt(address);
                if (function != null) {
                    Function thunked = function.isThunk()
                        ? function.getThunkedFunction(false)
                        : null;
                    writer.println(
                        "function=" + function.getName()
                            + " body=" + function.getBody().getNumAddresses()
                            + " thunk=" + function.isThunk()
                            + " thunked=" + (thunked == null ? "" : thunked.getEntryPoint()));
                } else {
                    writer.println("function=<none>");
                }
                int count = 0;
                Instruction instruction = getInstructionAt(address);
                while (instruction != null && count < 256) {
                    writer.println(instruction.getAddress() + "  " + instruction);
                    if (instruction.getMnemonicString().matches("RET|INT3")) {
                        break;
                    }
                    instruction = instruction.getNext();
                    count++;
                }
                writer.println();
            }
        }
    }
}
