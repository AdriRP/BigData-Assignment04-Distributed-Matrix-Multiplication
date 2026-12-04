import com.hazelcast.core.HazelcastInstance;
import com.hazelcast.core.HazelcastInstanceAware;
import com.hazelcast.map.IMap;
import com.hazelcast.nio.ObjectDataInput;
import com.hazelcast.nio.ObjectDataOutput;
import com.hazelcast.nio.serialization.DataSerializable;

import java.io.IOException;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.concurrent.Callable;

/**
 * The work of one worker: compute band b of C = A * B.
 *
 * Sent by the driver to worker b (IExecutorService.submitToMember), so it runs
 * on the worker that stores band b of A and where band b of C is written.
 * Steps, each timed separately with System.nanoTime on the worker:
 *   1. read band b of A from map "A" (stored on this worker)
 *   2. read every chunk of B from map "B" (band b is local, the others are
 *      stored on the other workers and travel over the network)
 *   3. compute band b of C with the blocked kernel, using the worker's pool of
 *      threads (ParallelBlocked.multiplyRows)
 *   4. write band b of C to map "C" (stored on this worker)
 * The task returns the four durations (ns) and the bytes received and sent by
 * the worker's network interface between the start of step 1 and the end of
 * step 4.
 */
public final class ComputeTask implements Callable<long[]>, DataSerializable, HazelcastInstanceAware {

    private int n;
    private int w;
    private int chunkRows;
    private int bs;
    private int band;
    private int[] partitionKeys;
    private transient HazelcastInstance hz;

    public ComputeTask() {
        // for deserialization
    }

    ComputeTask(int n, int w, int chunkRows, int bs, int band, int[] partitionKeys) {
        this.n = n;
        this.w = w;
        this.chunkRows = chunkRows;
        this.bs = bs;
        this.band = band;
        this.partitionKeys = partitionKeys;
    }

    @Override
    public void setHazelcastInstance(HazelcastInstance hz) {
        this.hz = hz;
    }

    @Override
    public long[] call() {
        Layout lay = new Layout(n, w, chunkRows);
        IMap<ChunkKey, MatrixChunk> mapA = hz.getMap("A");
        IMap<ChunkKey, MatrixChunk> mapB = hz.getMap("B");
        IMap<ChunkKey, MatrixChunk> mapC = hz.getMap("C");
        int r0 = lay.bandStart(band);
        int m = lay.bandEnd(band) - r0;

        long[] net0 = Layout.netBytes();
        long t0 = System.nanoTime();
        double[][] a = new double[m][];
        place(lay, mapA.getAll(new HashSet<>(lay.keys("A", band, partitionKeys))), a, r0);
        long t1 = System.nanoTime();
        double[][] b = new double[n][];
        place(lay, mapB.getAll(new HashSet<>(lay.keys("B", -1, partitionKeys))), b, 0);
        long t2 = System.nanoTime();
        double[][] c = new double[m][n];
        DistMember.pool().multiplyRows(a, b, c, n, bs, m);
        long t3 = System.nanoTime();
        Map<ChunkKey, MatrixChunk> out = new HashMap<>();
        for (ChunkKey k : lay.keys("C", band, partitionKeys)) {
            int[] ch = lay.chunks.get(k.index());
            double[][] rows = new double[ch[1] - ch[0]][];
            System.arraycopy(c, ch[0] - r0, rows, 0, rows.length);
            out.put(k, new MatrixChunk(rows));
        }
        mapC.putAll(out);
        long t4 = System.nanoTime();
        long[] net1 = Layout.netBytes();
        return new long[] {t1 - t0, t2 - t1, t3 - t2, t4 - t3, net1[0] - net0[0], net1[1] - net0[1]};
    }

    /** Copies the row references of the chunks into dest, whose row 0 is matrix row offset. */
    static void place(Layout lay, Map<ChunkKey, MatrixChunk> got, double[][] dest, int offset) {
        for (Map.Entry<ChunkKey, MatrixChunk> e : got.entrySet()) {
            int[] ch = lay.chunks.get(e.getKey().index());
            double[][] rows = e.getValue().rows();
            System.arraycopy(rows, 0, dest, ch[0] - offset, rows.length);
        }
        for (double[] row : dest) {
            if (row == null) {
                throw new IllegalStateException("missing chunk");
            }
        }
    }

    @Override
    public void writeData(ObjectDataOutput out) throws IOException {
        out.writeInt(n);
        out.writeInt(w);
        out.writeInt(chunkRows);
        out.writeInt(bs);
        out.writeInt(band);
        out.writeIntArray(partitionKeys);
    }

    @Override
    public void readData(ObjectDataInput in) throws IOException {
        n = in.readInt();
        w = in.readInt();
        chunkRows = in.readInt();
        bs = in.readInt();
        band = in.readInt();
        partitionKeys = in.readIntArray();
    }
}
