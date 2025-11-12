// ========== AttributeGainResult.java ==========
import java.io.Serializable;

public class AttributeGainResult implements Serializable {
    private static final long serialVersionUID = 1L;
    
    public String partyId;
    public int attributeIndex;
    public double gain;
    public String attributeName;
    
    public AttributeGainResult(String partyId, int attributeIndex, double gain, String attributeName) {
        this.partyId = partyId;
        this.attributeIndex = attributeIndex;
        this.gain = gain;
        this.attributeName = attributeName;
    }
    
    @Override
    public String toString() {
        return String.format("Party: %s, Attribute: %s (index %d), Gain: %.4f", 
                           partyId, attributeName, attributeIndex, gain);
    }
}
