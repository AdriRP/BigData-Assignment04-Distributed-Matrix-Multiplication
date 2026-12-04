import com.hazelcast.client.HazelcastClient;
import com.hazelcast.client.config.ClientConfig;
import com.hazelcast.cluster.Member;
import com.hazelcast.core.HazelcastInstance;
import com.hazelcast.core.IExecutorService;
import com.hazelcast.map.IMap;

import java.lang.management.ManagementFactory;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Driver of the distributed multiplication: a Hazelcast client that is not a
 * cluster member (it stores no data and computes nothing).
 *
 *   java DistDriver <n> <A.bin> <B.bin> <blockSize> <chunkRows> <warmups> <reps>
 *                   <workers> <host1,host2,...> <out.bin|-> [--hold]
 *
 * Every repetition is one complete multiplication, timed end to end on the
 * driver with System.nanoTime, in three phases that do not overlap (each one
 * starts after the previous one has returned):
 *   distribute  putAll of the chunks of A and B into maps "A" and "B"; band b
 *               of each matrix is stored on worker b
 *   compute     one ComputeTask per worker; returns when every worker has
 *               written its band of C
 *   collect     getAll of every chunk of C into the driver's n x n result
 * Outside the timed region: reading the input files, connecting to the
 * cluster, and clearing the three maps before each repetition.
 *
 * Output lines:
 *   T,dist,<W|M>,<index>,<total ns>,<distribute ns>,<compute ns>,<collect ns>,
 *     <checksum>,<driver bytes sent in distribute>,<driver bytes received in collect>
 *   P,<W|M>,<index>,<worker>,<read_A ns>,<read_B ns>,<kernel ns>,<write_C ns>,
 *     <worker bytes received>,<worker bytes sent>        one per worker and repetition
 *   I,<key>,<value>
 *   DONE
 */
public final class DistDriver {

    private static final Logger HZ_LOG = Logger.getLogger("com.hazelcast");

    public static void main(String[] args) {
        try {
            run(args);
        } catch (Throwable e) {
            e.printStackTrace();
            System.exit(1); // the client's threads would otherwise keep the JVM alive
        }
        System.exit(0);
    }

    static void run(String[] args) throws Exception {
        int n = Integer.parseInt(args[0]);
        String pathA = args[1];
        String pathB = args[2];
        int bs = Integer.parseInt(args[3]);
        int chunkRows = Integer.parseInt(args[4]);
        int warmups = Integer.parseInt(args[5]);
        int reps = Integer.parseInt(args[6]);
        int w = Integer.parseInt(args[7]);
        String[] hosts = args[8].split(",");
        String out = args[9];
        boolean hold = args[args.length - 1].equals("--hold");
        HZ_LOG.setLevel(Level.WARNING);

        double[][] a = Bench.readMatrix(pathA, n);
        double[][] b = Bench.readMatrix(pathB, n);
        double[][] c = new double[n][];
        Layout lay = new Layout(n, w, chunkRows);

        ClientConfig cc = new ClientConfig();
        cc.setClusterName(DistMember.CLUSTER);
        for (String h : hosts) {
            cc.getNetworkConfig().addAddress(h + ":5701");
        }
        HazelcastInstance client = HazelcastClient.newHazelcastClient(cc);
        while (client.getCluster().getMembers().size() < w) {
            Thread.sleep(50);
        }
        List<Member> workers = new ArrayList<>(client.getCluster().getMembers());
        workers.sort(Comparator.comparingInt(m -> Integer.parseInt(m.getAttribute("worker"))));
        IMap<ChunkKey, MatrixChunk> mapA = client.getMap("A");
        IMap<ChunkKey, MatrixChunk> mapB = client.getMap("B");
        IMap<ChunkKey, MatrixChunk> mapC = client.getMap("C");
        IExecutorService exec = client.getExecutorService("mm");
        Bench.info("workers", w);
        Bench.info("chunks_per_matrix", lay.chunks.size());

        for (int r = 0; r < warmups + reps; r++) {
            mapA.clear();
            mapB.clear();
            mapC.clear();
            int[] pk = Layout.partitionKeys(client.getPartitionService(), workers);
            for (int i = 0; i < n; i++) {
                c[i] = null;
            }

            long[] net0 = Layout.netBytes();
            long t0 = System.nanoTime();
            mapA.putAll(chunks(lay, "A", a, pk));
            mapB.putAll(chunks(lay, "B", b, pk));
            long t1 = System.nanoTime();
            long[] net1 = Layout.netBytes();

            List<Future<long[]>> futures = new ArrayList<>(w);
            for (int band = 0; band < w; band++) {
                futures.add(exec.submitToMember(new ComputeTask(n, w, chunkRows, bs, band, pk), workers.get(band)));
            }
            List<long[]> steps = new ArrayList<>(w);
            for (Future<long[]> f : futures) {
                steps.add(get(f));
            }
            long t2 = System.nanoTime();
            long[] net2 = Layout.netBytes();

            ComputeTask.place(lay, mapC.getAll(new HashSet<>(lay.keys("C", -1, pk))), c, 0);
            long t3 = System.nanoTime();
            long[] net3 = Layout.netBytes();

            boolean warm = r < warmups;
            String kind = warm ? "W" : "M";
            int idx = warm ? r : r - warmups;
            System.out.println("T,dist," + kind + "," + idx + "," + (t3 - t0) + "," + (t1 - t0) + "," + (t2 - t1)
                    + "," + (t3 - t2) + "," + String.format(Locale.ROOT, "%.17g", DenseMethods.checksum(c))
                    + "," + diff(net1[1], net0[1]) + "," + diff(net3[0], net2[0]));
            for (int band = 0; band < w; band++) {
                long[] s = steps.get(band);
                System.out.println("P," + kind + "," + idx + "," + band + "," + s[0] + "," + s[1] + "," + s[2] + ","
                        + s[3] + "," + s[4] + "," + s[5]);
            }
            System.out.flush();
        }
        Bench.info("driver_jvm_live_threads", ManagementFactory.getThreadMXBean().getThreadCount());
        Bench.info("result_sha256", Bench.sha256(c));
        if (!out.equals("-")) {
            Bench.writeMatrix(out, c);
        }
        client.shutdown();
        System.out.println("DONE");
        System.out.flush();
        if (hold) {
            System.in.read();
        }
    }

    /** The chunks of one matrix, keyed so that band b goes to worker b; rows are referenced, not copied. */
    static Map<ChunkKey, MatrixChunk> chunks(Layout lay, String matrix, double[][] m, int[] pk) {
        Map<ChunkKey, MatrixChunk> map = new HashMap<>();
        for (ChunkKey k : lay.keys(matrix, -1, pk)) {
            int[] ch = lay.chunks.get(k.index());
            double[][] rows = new double[ch[1] - ch[0]][];
            System.arraycopy(m, ch[0], rows, 0, rows.length);
            map.put(k, new MatrixChunk(rows));
        }
        return map;
    }

    static long[] get(Future<long[]> f) throws InterruptedException {
        try {
            return f.get();
        } catch (ExecutionException e) {
            throw new IllegalStateException(e.getCause());
        }
    }

    static long diff(long after, long before) {
        return after < 0 || before < 0 ? -1 : after - before;
    }
}
