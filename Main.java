// ========== Main.java ==========
import java.util.*;

public class Main {
    public static void main(String[] args) {
        try {
            // Example usage for distributed learning
            System.out.println("=== Distributed C5.0 Implementation ===\n");
            
            // Create parties with vertically partitioned data
            List<Party> parties = new ArrayList<>();
            
            // Party 1: hypothyroid data
            Party party1 = new Party("Party1", "hypothyroid.arff", 5001, 
                                    Arrays.asList("localhost:5002"));
            party1.loadValuesFile("hypothyroid.values");
            parties.add(party1);
            
            // Party 2: iris data
            Party party2 = new Party("Party2", "iris.arff", 5002, 
                                    Arrays.asList("localhost:5001"));
            party2.loadValuesFile("iris.values");
            parties.add(party2);
            
            // Build distributed classifier
            DistributedC50 classifier = new DistributedC50(parties);
            classifier.buildClassifier();
            
            System.out.println("\n=== Training Complete ===");
            
        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}

