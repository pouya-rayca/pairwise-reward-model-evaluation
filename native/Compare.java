import java.io.BufferedReader;
import java.io.IOException;
import java.io.StringReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.TreeSet;

/** Compare named measurements across implementations, independent of row order. */
public class Compare {
    record Tolerance(double absolute, double relative) {
        Tolerance {
            if (!(absolute >= 0 && relative >= 0) || !Double.isFinite(absolute + relative)) {
                throw new IllegalArgumentException("Invalid tolerance");
            }
        }

        boolean accepts(double expected, double observed) {
            double budget = absolute + relative * Math.abs(expected);
            return Double.isFinite(budget) && Math.abs(observed - expected) <= budget;
        }
    }

    record Difference(String metric, Double expected, Double observed) {}

    static Map<String, Double> read(BufferedReader reader) throws IOException {
        var metrics = new TreeMap<String, Double>();
        String line;
        int n = 0;
        while ((line = reader.readLine()) != null) {
            n++;
            var fields = line.split("\t", -1);
            if (fields.length != 2 || !fields[0].matches("[a-z][a-z0-9_]*")) {
                throw new IOException("Malformed measurement at line " + n);
            }
            double number = Double.parseDouble(fields[1]);
            if (!Double.isFinite(number) || metrics.putIfAbsent(fields[0], number) != null) {
                throw new IOException("Duplicate or non-finite measurement at line " + n);
            }
        }
        if (metrics.isEmpty()) throw new IOException("No measurements");
        return metrics;
    }

    static List<Difference> compare(Map<String, Double> expected, Map<String, Double> actual, Tolerance t) {
        var keys = new TreeSet<>(expected.keySet());
        keys.addAll(actual.keySet());
        var errors = new ArrayList<Difference>();
        for (String name : keys) {
            Double left = expected.get(name);
            Double right = actual.get(name);
            if (left == null || right == null || !t.accepts(left, right)) {
                errors.add(new Difference(name, left, right));
            }
        }
        return errors;
    }

    static void selfTest() throws IOException {
        var t = new Tolerance(1e-10, 1e-8);
        var ref = Map.of("a", 0.0, "b", 1e6);
        if (!compare(ref, Map.of("b", 1e6 + 0.001, "a", 1e-11), t).isEmpty()) {
            throw new AssertionError("Within-budget change rejected");
        }
        if (compare(ref, Map.of("b", 1e6 + 1, "c", 1.0), t).size() != 3) {
            throw new AssertionError("Missing, additional and changed keys must be distinguished");
        }
        for (String bad : List.of("", "x\tNaN", "x\tInfinity", "x\t1\nx\t2", "x y")) {
            try {
                read(new BufferedReader(new StringReader(bad)));
                throw new AssertionError("Accepted invalid input");
            } catch (IOException expected) {
                // All cases above violate the interchange contract.
            }
        }
    }

    public static void main(String[] args) throws IOException {
        if (args.length == 1 && args[0].equals("--test")) {
            selfTest();
            return;
        }
        if (args.length != 2) throw new IllegalArgumentException("Expected reference.tsv observed.tsv");
        try (var left = Files.newBufferedReader(Path.of(args[0]));
             var right = Files.newBufferedReader(Path.of(args[1]))) {
            var reference = read(left);
            var errors = compare(reference, read(right), new Tolerance(1e-9, 1e-7));
            for (Difference error : errors) System.err.println(error);
            if (!errors.isEmpty()) System.exit(1);
            System.out.printf("Verified %d measurements%n", reference.size());
        }
    }
}
