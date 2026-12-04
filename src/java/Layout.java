import com.hazelcast.cluster.Member;
import com.hazelcast.partition.Partition;
import com.hazelcast.partition.PartitionService;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * How the matrices are split, shared by the driver and the workers.
 *
 * The n rows of each matrix are split into w bands of contiguous rows, one per
 * worker, whose sizes differ by at most one row (band b holds rows
 * floor(n b / w) to floor(n (b + 1) / w) - 1, as in the parallel method of
 * Assignment 3). Each band is stored as chunks of at most chunkRows rows,
 * numbered consecutively over the whole matrix. A, B and C use the same
 * layout: band b of A and of C, and band b of B, are stored on worker b.
 */
final class Layout {

    final int n;
    final int w;
    final int chunkRows;
    /** chunks[i] = {first row, end row (exclusive), band} of chunk i. */
    final List<int[]> chunks = new ArrayList<>();

    Layout(int n, int w, int chunkRows) {
        this.n = n;
        this.w = w;
        this.chunkRows = chunkRows;
        for (int b = 0; b < w; b++) {
            int end = bandEnd(b);
            for (int r = bandStart(b); r < end; r += chunkRows) {
                chunks.add(new int[] {r, Math.min(r + chunkRows, end), b});
            }
        }
    }

    int bandStart(int b) {
        return (int) ((long) n * b / w);
    }

    int bandEnd(int b) {
        return (int) ((long) n * (b + 1) / w);
    }

    /** Keys of the chunks of band b (or of every band if b < 0) of the given matrix. */
    List<ChunkKey> keys(String matrix, int b, int[] partitionKeys) {
        List<ChunkKey> out = new ArrayList<>();
        for (int i = 0; i < chunks.size(); i++) {
            int band = chunks.get(i)[2];
            if (b < 0 || band == b) {
                out.add(new ChunkKey(matrix, i, partitionKeys[band]));
            }
        }
        return out;
    }

    /**
     * For each worker, in order, the smallest integer whose Hazelcast partition
     * that worker owns. Keys with this partition key are stored on that worker.
     * Waits until the partition table has an owner for every partition.
     */
    static int[] partitionKeys(PartitionService ps, List<Member> workers) throws InterruptedException {
        for (Partition p : ps.getPartitions()) {
            while (p.getOwner() == null) {
                Thread.sleep(50);
            }
        }
        int[] pk = new int[workers.size()];
        for (int b = 0; b < workers.size(); b++) {
            Member target = workers.get(b);
            int k = 0;
            while (!target.getUuid().equals(ps.getPartition(k).getOwner().getUuid())) {
                k++;
            }
            pk[b] = k;
        }
        return pk;
    }

    /** Bytes received and sent by this container's network interface eth0 (-1 if not available). */
    static long[] netBytes() {
        try {
            Path dir = Path.of("/sys/class/net/eth0/statistics");
            return new long[] {Long.parseLong(Files.readString(dir.resolve("rx_bytes")).trim()),
                    Long.parseLong(Files.readString(dir.resolve("tx_bytes")).trim())};
        } catch (IOException | RuntimeException e) {
            return new long[] {-1, -1};
        }
    }
}
