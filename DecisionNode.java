// ========== DecisionNode.java ==========
import java.util.Map;

public class DecisionNode {
    public int attributeIndex;
    public String attributeName;
    public Double splitValue; // For numeric attributes
    public boolean isLeaf;
    public double classValue;
    public String className;
    public Map<String, DecisionNode> children;
}
