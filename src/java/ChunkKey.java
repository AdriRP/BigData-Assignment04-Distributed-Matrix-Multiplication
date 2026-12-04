import com.hazelcast.nio.ObjectDataInput;
import com.hazelcast.nio.ObjectDataOutput;
import com.hazelcast.nio.serialization.DataSerializable;
import com.hazelcast.partition.PartitionAware;

import java.io.IOException;
import java.util.Objects;

/**
 * Key of one chunk (a group of consecutive rows) of matrix A, B or C in the
 * distributed maps.
 *
 * Hazelcast stores each map entry in one of its partitions, and each partition
 * is owned by one cluster member. A key that implements PartitionAware is
 * placed in the partition of getPartitionKey() instead of the partition of the
 * whole key. The driver chooses, for each worker, an integer partition key
 * whose partition that worker owns (Layout.partitionKeys), so the chunks of
 * band b are stored on worker b.
 */
public final class ChunkKey implements PartitionAware<Integer>, DataSerializable {

    private String matrix;
    private int index;
    private int partitionKey;

    public ChunkKey() {
        // for deserialization
    }

    ChunkKey(String matrix, int index, int partitionKey) {
        this.matrix = matrix;
        this.index = index;
        this.partitionKey = partitionKey;
    }

    int index() {
        return index;
    }

    @Override
    public Integer getPartitionKey() {
        return partitionKey;
    }

    @Override
    public void writeData(ObjectDataOutput out) throws IOException {
        out.writeString(matrix);
        out.writeInt(index);
        out.writeInt(partitionKey);
    }

    @Override
    public void readData(ObjectDataInput in) throws IOException {
        matrix = in.readString();
        index = in.readInt();
        partitionKey = in.readInt();
    }

    @Override
    public boolean equals(Object o) {
        return o instanceof ChunkKey k && k.index == index && k.partitionKey == partitionKey
                && k.matrix.equals(matrix);
    }

    @Override
    public int hashCode() {
        return Objects.hash(matrix, index, partitionKey);
    }

    @Override
    public String toString() {
        return matrix + "[" + index + "]@" + partitionKey;
    }
}
