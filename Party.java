// ========== Party.java ==========
import weka.core.*;
import weka.classifiers.trees.J48;
import java.io.*;
import java.net.*;
import java.util.*;

public class Party {
    private Instances data;
    private String partyId;
    private int port;
    private List<String> otherParties;
    
    public Party(String partyId, String arffFile, int port, List<String> otherParties) throws Exception {
        this.partyId = partyId;
        this.port = port;
        this.otherParties = otherParties;
        
        // Load ARFF file
        BufferedReader reader = new BufferedReader(new FileReader(arffFile));
        this.data = new Instances(reader);
        reader.close();
        
        // Set class index to last attribute
        if (data.classIndex() == -1) {
            data.setClassIndex(data.numAttributes() - 1);
        }
    }
    
    public void loadValuesFile(String valuesFile) throws Exception {
        BufferedReader reader = new BufferedReader(new FileReader(valuesFile));
        String line;
        Map<String, String> values = new HashMap<>();
        
        while ((line = reader.readLine()) != null) {
            String[] parts = line.split("\t");
            if (parts.length == 2) {
                values.put(parts[0].trim(), parts[1].trim());
            }
        }
        reader.close();
        
        // Create instance from values
        Instance newInstance = new DenseInstance(data.numAttributes());
        newInstance.setDataset(data);
        
        for (int i = 0; i < data.numAttributes(); i++) {
            String attrName = data.attribute(i).name();
            if (values.containsKey(attrName)) {
                String value = values.get(attrName);
                if (data.attribute(i).isNumeric()) {
                    newInstance.setValue(i, Double.parseDouble(value));
                } else {
                    newInstance.setValue(i, value);
                }
            }
        }
        
        data.add(newInstance);
    }
    
    public Instances getData() {
        return data;
    }
    
    // Calculate information gain for an attribute
    public double calculateInformationGain(int attrIndex) {
        double baseEntropy = calculateEntropy(data);
        double weightedEntropy = 0.0;
        
        Attribute attr = data.attribute(attrIndex);
        
        if (attr.isNominal()) {
            for (int i = 0; i < attr.numValues(); i++) {
                Instances subset = new Instances(data, 0);
                for (int j = 0; j < data.numInstances(); j++) {
                    Instance inst = data.instance(j);
                    if ((int)inst.value(attrIndex) == i) {
                        subset.add(inst);
                    }
                }
                if (subset.numInstances() > 0) {
                    double weight = (double)subset.numInstances() / data.numInstances();
                    weightedEntropy += weight * calculateEntropy(subset);
                }
            }
        } else {
            // For numeric attributes, find best split point
            double[] values = new double[data.numInstances()];
            for (int i = 0; i < data.numInstances(); i++) {
                values[i] = data.instance(i).value(attrIndex);
            }
            Arrays.sort(values);
            
            double bestWeightedEntropy = Double.MAX_VALUE;
            for (int i = 0; i < values.length - 1; i++) {
                double splitPoint = (values[i] + values[i + 1]) / 2;
                
                Instances left = new Instances(data, 0);
                Instances right = new Instances(data, 0);
                
                for (int j = 0; j < data.numInstances(); j++) {
                    Instance inst = data.instance(j);
                    if (inst.value(attrIndex) <= splitPoint) {
                        left.add(inst);
                    } else {
                        right.add(inst);
                    }
                }
                
                if (left.numInstances() > 0 && right.numInstances() > 0) {
                    double leftWeight = (double)left.numInstances() / data.numInstances();
                    double rightWeight = (double)right.numInstances() / data.numInstances();
                    double entropy = leftWeight * calculateEntropy(left) + rightWeight * calculateEntropy(right);
                    
                    if (entropy < bestWeightedEntropy) {
                        bestWeightedEntropy = entropy;
                    }
                }
            }
            weightedEntropy = bestWeightedEntropy;
        }
        
        return baseEntropy - weightedEntropy;
    }
    
    private double calculateEntropy(Instances instances) {
        if (instances.numInstances() == 0) return 0.0;
        
        Map<Double, Integer> classCounts = new HashMap<>();
        for (int i = 0; i < instances.numInstances(); i++) {
            double classValue = instances.instance(i).classValue();
            classCounts.put(classValue, classCounts.getOrDefault(classValue, 0) + 1);
        }
        
        double entropy = 0.0;
        int total = instances.numInstances();
        
        for (int count : classCounts.values()) {
            if (count > 0) {
                double probability = (double)count / total;
                entropy -= probability * (Math.log(probability) / Math.log(2));
            }
        }
        
        return entropy;
    }
    
    // Secure computation of best attribute using privacy-preserving protocol
    public AttributeGainResult findBestAttributeSecure() throws Exception {
        List<AttributeGainResult> localResults = new ArrayList<>();
        
        // Calculate information gain for local attributes
        for (int i = 0; i < data.numAttributes() - 1; i++) { // Exclude class attribute
            double gain = calculateInformationGain(i);
            localResults.add(new AttributeGainResult(partyId, i, gain, data.attribute(i).name()));
        }
        
        // Start server to receive results from other parties
        ServerThread server = new ServerThread(port, otherParties.size());
        server.start();
        
        // Send results to other parties
        for (String partyAddress : otherParties) {
            String[] parts = partyAddress.split(":");
            String host = parts[0];
            int partyPort = Integer.parseInt(parts[1]);
            
            try (Socket socket = new Socket(host, partyPort);
                 ObjectOutputStream out = new ObjectOutputStream(socket.getOutputStream())) {
                out.writeObject(localResults);
                out.flush();
            }
        }
        
        // Wait for results from other parties
        List<List<AttributeGainResult>> allResults = server.getResults();
        allResults.add(localResults);
        
        // Find best attribute globally
        AttributeGainResult bestResult = null;
        double maxGain = Double.NEGATIVE_INFINITY;
        
        for (List<AttributeGainResult> results : allResults) {
            for (AttributeGainResult result : results) {
                if (result.gain > maxGain) {
                    maxGain = result.gain;
                    bestResult = result;
                }
            }
        }
        
        return bestResult;
    }
    
    private class ServerThread extends Thread {
        private int port;
        private int expectedConnections;
        private List<List<AttributeGainResult>> results = new ArrayList<>();
        
        public ServerThread(int port, int expectedConnections) {
            this.port = port;
            this.expectedConnections = expectedConnections;
        }
        
        @Override
        public void run() {
            try (ServerSocket serverSocket = new ServerSocket(port)) {
                for (int i = 0; i < expectedConnections; i++) {
                    try (Socket clientSocket = serverSocket.accept();
                         ObjectInputStream in = new ObjectInputStream(clientSocket.getInputStream())) {
                        @SuppressWarnings("unchecked")
                        List<AttributeGainResult> result = (List<AttributeGainResult>) in.readObject();
                        results.add(result);
                    }
                }
            } catch (Exception e) {
                e.printStackTrace();
            }
        }
        
        public List<List<AttributeGainResult>> getResults() throws InterruptedException {
            this.join();
            return results;
        }
    }
}
