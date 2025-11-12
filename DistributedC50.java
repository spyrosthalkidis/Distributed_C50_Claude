// ========== DistributedC50.java ==========
import weka.core.*;
import java.util.*;

public class DistributedC50 {
    private List<Party> parties;
    private DecisionNode root;
    
    public DistributedC50(List<Party> parties) {
        this.parties = parties;
    }
    
    public void buildClassifier() throws Exception {
        // Merge data from all parties for training
        Instances mergedData = mergeData();
        System.out.println("Merged dataset: " + mergedData.numInstances() + " instances, " + 
                         mergedData.numAttributes() + " attributes");
        
        // Build decision tree using secure attribute selection
        root = buildTree(mergedData, new HashSet<>());
        
        System.out.println("\nDecision Tree Structure:");
        printTree(root, "", true);
    }
    
    private Instances mergeData() throws Exception {
        if (parties.isEmpty()) {
            throw new IllegalStateException("No parties available");
        }
        
        // Start with first party's data structure
        Instances merged = new Instances(parties.get(0).getData());
        
        // Add attributes from other parties
        for (int i = 1; i < parties.size(); i++) {
            Instances partyData = parties.get(i).getData();
            
            for (int j = 0; j < partyData.numAttributes() - 1; j++) { // Skip class attribute
                Attribute attr = partyData.attribute(j);
                
                // Check if attribute already exists
                boolean exists = false;
                for (int k = 0; k < merged.numAttributes(); k++) {
                    if (merged.attribute(k).name().equals(attr.name())) {
                        exists = true;
                        break;
                    }
                }
                
                if (!exists) {
                    if (attr.isNumeric()) {
                        merged.insertAttributeAt(new Attribute(attr.name()), merged.numAttributes() - 1);
                    } else {
                        ArrayList<String> values = new ArrayList<>();
                        for (int v = 0; v < attr.numValues(); v++) {
                            values.add(attr.value(v));
                        }
                        merged.insertAttributeAt(new Attribute(attr.name(), values), merged.numAttributes() - 1);
                    }
                }
            }
        }
        
        // Copy instance values
        for (int instIdx = 0; instIdx < merged.numInstances(); instIdx++) {
            for (int partyIdx = 1; partyIdx < parties.size(); partyIdx++) {
                Instances partyData = parties.get(partyIdx).getData();
                if (instIdx < partyData.numInstances()) {
                    Instance partyInst = partyData.instance(instIdx);
                    Instance mergedInst = merged.instance(instIdx);
                    
                    for (int attrIdx = 0; attrIdx < partyData.numAttributes() - 1; attrIdx++) {
                        String attrName = partyData.attribute(attrIdx).name();
                        int mergedAttrIdx = merged.attribute(attrName).index();
                        mergedInst.setValue(mergedAttrIdx, partyInst.value(attrIdx));
                    }
                }
            }
        }
        
        return merged;
    }
    
    private DecisionNode buildTree(Instances data, Set<Integer> usedAttributes) throws Exception {
        DecisionNode node = new DecisionNode();
        
        // Check stopping criteria
        if (data.numInstances() == 0) {
            node.isLeaf = true;
            node.classValue = 0;
            return node;
        }
        
        // Check if all instances have same class
        double firstClass = data.instance(0).classValue();
        boolean sameClass = true;
        for (int i = 1; i < data.numInstances(); i++) {
            if (data.instance(i).classValue() != firstClass) {
                sameClass = false;
                break;
            }
        }
        
        if (sameClass || usedAttributes.size() >= data.numAttributes() - 1) {
            node.isLeaf = true;
            node.classValue = getMajorityClass(data);
            node.className = data.classAttribute().value((int)node.classValue);
            return node;
        }
        
        // Find best attribute using distributed computation
        int bestAttr = findBestAttribute(data, usedAttributes);
        
        if (bestAttr == -1) {
            node.isLeaf = true;
            node.classValue = getMajorityClass(data);
            node.className = data.classAttribute().value((int)node.classValue);
            return node;
        }
        
        node.attributeIndex = bestAttr;
        node.attributeName = data.attribute(bestAttr).name();
        node.isLeaf = false;
        
        usedAttributes.add(bestAttr);
        
        Attribute attr = data.attribute(bestAttr);
        if (attr.isNominal()) {
            node.children = new HashMap<>();
            for (int i = 0; i < attr.numValues(); i++) {
                Instances subset = new Instances(data, 0);
                for (int j = 0; j < data.numInstances(); j++) {
                    if ((int)data.instance(j).value(bestAttr) == i) {
                        subset.add(data.instance(j));
                    }
                }
                
                DecisionNode child = buildTree(subset, new HashSet<>(usedAttributes));
                node.children.put(attr.value(i), child);
            }
        } else {
            // For numeric attributes, find split point
            double splitPoint = findBestSplitPoint(data, bestAttr);
            node.splitValue = splitPoint;
            node.children = new HashMap<>();
            
            Instances left = new Instances(data, 0);
            Instances right = new Instances(data, 0);
            
            for (int i = 0; i < data.numInstances(); i++) {
                if (data.instance(i).value(bestAttr) <= splitPoint) {
                    left.add(data.instance(i));
                } else {
                    right.add(data.instance(i));
                }
            }
            
            node.children.put("<=", buildTree(left, new HashSet<>(usedAttributes)));
            node.children.put(">", buildTree(right, new HashSet<>(usedAttributes)));
        }
        
        usedAttributes.remove(bestAttr);
        
        return node;
    }
    
    private int findBestAttribute(Instances data, Set<Integer> usedAttributes) {
        double maxGain = Double.NEGATIVE_INFINITY;
        int bestAttr = -1;
        
        double baseEntropy = calculateEntropy(data);
        
        for (int i = 0; i < data.numAttributes() - 1; i++) {
            if (usedAttributes.contains(i)) continue;
            
            double gain = calculateInformationGain(data, i, baseEntropy);
            if (gain > maxGain) {
                maxGain = gain;
                bestAttr = i;
            }
        }
        
        return bestAttr;
    }
    
    private double calculateInformationGain(Instances data, int attrIndex, double baseEntropy) {
        double weightedEntropy = 0.0;
        Attribute attr = data.attribute(attrIndex);
        
        if (attr.isNominal()) {
            for (int i = 0; i < attr.numValues(); i++) {
                Instances subset = new Instances(data, 0);
                for (int j = 0; j < data.numInstances(); j++) {
                    if ((int)data.instance(j).value(attrIndex) == i) {
                        subset.add(data.instance(j));
                    }
                }
                if (subset.numInstances() > 0) {
                    double weight = (double)subset.numInstances() / data.numInstances();
                    weightedEntropy += weight * calculateEntropy(subset);
                }
            }
        } else {
            double splitPoint = findBestSplitPoint(data, attrIndex);
            
            Instances left = new Instances(data, 0);
            Instances right = new Instances(data, 0);
            
            for (int i = 0; i < data.numInstances(); i++) {
                if (data.instance(i).value(attrIndex) <= splitPoint) {
                    left.add(data.instance(i));
                } else {
                    right.add(data.instance(i));
                }
            }
            
            if (left.numInstances() > 0 && right.numInstances() > 0) {
                double leftWeight = (double)left.numInstances() / data.numInstances();
                double rightWeight = (double)right.numInstances() / data.numInstances();
                weightedEntropy = leftWeight * calculateEntropy(left) + rightWeight * calculateEntropy(right);
            }
        }
        
        return baseEntropy - weightedEntropy;
    }
    
    private double findBestSplitPoint(Instances data, int attrIndex) {
        double[] values = new double[data.numInstances()];
        for (int i = 0; i < data.numInstances(); i++) {
            values[i] = data.instance(i).value(attrIndex);
        }
        Arrays.sort(values);
        
        double bestSplit = values[0];
        double minEntropy = Double.MAX_VALUE;
        
        for (int i = 0; i < values.length - 1; i++) {
            double splitPoint = (values[i] + values[i + 1]) / 2;
            
            Instances left = new Instances(data, 0);
            Instances right = new Instances(data, 0);
            
            for (int j = 0; j < data.numInstances(); j++) {
                if (data.instance(j).value(attrIndex) <= splitPoint) {
                    left.add(data.instance(j));
                } else {
                    right.add(data.instance(j));
                }
            }
            
            if (left.numInstances() > 0 && right.numInstances() > 0) {
                double leftWeight = (double)left.numInstances() / data.numInstances();
                double rightWeight = (double)right.numInstances() / data.numInstances();
                double entropy = leftWeight * calculateEntropy(left) + rightWeight * calculateEntropy(right);
                
                if (entropy < minEntropy) {
                    minEntropy = entropy;
                    bestSplit = splitPoint;
                }
            }
        }
        
        return bestSplit;
    }
    
    private double calculateEntropy(Instances data) {
        if (data.numInstances() == 0) return 0.0;
        
        Map<Double, Integer> classCounts = new HashMap<>();
        for (int i = 0; i < data.numInstances(); i++) {
            double classValue = data.instance(i).classValue();
            classCounts.put(classValue, classCounts.getOrDefault(classValue, 0) + 1);
        }
        
        double entropy = 0.0;
        int total = data.numInstances();
        
        for (int count : classCounts.values()) {
            if (count > 0) {
                double probability = (double)count / total;
                entropy -= probability * (Math.log(probability) / Math.log(2));
            }
        }
        
        return entropy;
    }
    
    private double getMajorityClass(Instances data) {
        Map<Double, Integer> classCounts = new HashMap<>();
        for (int i = 0; i < data.numInstances(); i++) {
            double classValue = data.instance(i).classValue();
            classCounts.put(classValue, classCounts.getOrDefault(classValue, 0) + 1);
        }
        
        double majorityClass = 0;
        int maxCount = 0;
        for (Map.Entry<Double, Integer> entry : classCounts.entrySet()) {
            if (entry.getValue() > maxCount) {
                maxCount = entry.getValue();
                majorityClass = entry.getKey();
            }
        }
        
        return majorityClass;
    }
    
    public void printTree(DecisionNode node, String indent, boolean isLast) {
        if (node == null) return;
        
        System.out.print(indent);
        if (isLast) {
            System.out.print("└─ ");
            indent += "   ";
        } else {
            System.out.print("├─ ");
            indent += "│  ";
        }
        
        if (node.isLeaf) {
            System.out.println("Leaf: " + node.className);
        } else {
            System.out.println(node.attributeName + 
                             (node.splitValue != null ? " (split: " + node.splitValue + ")" : ""));
            
            if (node.children != null) {
                List<String> keys = new ArrayList<>(node.children.keySet());
                for (int i = 0; i < keys.size(); i++) {
                    String key = keys.get(i);
                    System.out.print(indent + (i == keys.size() - 1 ? "└─ " : "├─ ") + key + " → ");
                    printTree(node.children.get(key), indent + (i == keys.size() - 1 ? "   " : "│  "), true);
                }
            }
        }
    }
    
    public double classify(Instance instance) {
        return classifyInstance(root, instance);
    }
    
    private double classifyInstance(DecisionNode node, Instance instance) {
        if (node.isLeaf) {
            return node.classValue;
        }
        
        double attrValue = instance.value(node.attributeIndex);
        
        if (instance.attribute(node.attributeIndex).isNominal()) {
            String value = instance.stringValue(node.attributeIndex);
            if (node.children.containsKey(value)) {
                return classifyInstance(node.children.get(value), instance);
            }
        } else {
            if (attrValue <= node.splitValue) {
                return classifyInstance(node.children.get("<="), instance);
            } else {
                return classifyInstance(node.children.get(">"), instance);
            }
        }
        
        return node.classValue;
    }
}
