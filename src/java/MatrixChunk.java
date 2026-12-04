import com.hazelcast.nio.ObjectDataInput;
import com.hazelcast.nio.ObjectDataOutput;
import com.hazelcast.nio.serialization.DataSerializable;

import java.io.IOException;

/**
 * A group of consecutive rows of a matrix, the value stored in the distributed
 * maps. Serialised by Hazelcast's DataSerializable interface: the row count,
 * then each row as a double array (8 bytes per element plus a 4-byte length).
 * The rows are referenced, not copied, when a chunk is built.
 */
public final class MatrixChunk implements DataSerializable {

    private double[][] rows;

    public MatrixChunk() {
        // for deserialization
    }

    MatrixChunk(double[][] rows) {
        this.rows = rows;
    }

    double[][] rows() {
        return rows;
    }

    @Override
    public void writeData(ObjectDataOutput out) throws IOException {
        out.writeInt(rows.length);
        for (double[] r : rows) {
            out.writeDoubleArray(r);
        }
    }

    @Override
    public void readData(ObjectDataInput in) throws IOException {
        rows = new double[in.readInt()][];
        for (int i = 0; i < rows.length; i++) {
            rows[i] = in.readDoubleArray();
        }
    }
}
