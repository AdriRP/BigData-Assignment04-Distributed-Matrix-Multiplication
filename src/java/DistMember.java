import com.hazelcast.config.Config;
import com.hazelcast.config.JoinConfig;
import com.hazelcast.config.MapConfig;
import com.hazelcast.config.NetworkConfig;
import com.hazelcast.core.Hazelcast;
import com.hazelcast.core.HazelcastInstance;

import java.lang.management.ManagementFactory;
import java.util.Arrays;
import java.util.List;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * One worker: a Hazelcast cluster member that stores chunks of A, B and C and
 * runs ComputeTask with a pool of t kernel threads.
 *
 *   java DistMember <workerIndex> <workers> <host1,host2,...> <threads> <blockSize>
 *
 * The member first creates its kernel pool and pre-warms the kernel exactly as
 * the Assignment 3 harness (Bench.prewarm). It then joins the cluster through
 * TCP/IP using the given host names (the worker containers), waits until every
 * worker has joined and the partition table is stable, and prints "READY". It
 * then serves requests until stopped.
 */
public final class DistMember {

    static final String CLUSTER = "a4";
    private static ParallelBlocked pool;
    // kept in a field so the logger configuration is not garbage-collected
    private static final Logger HZ_LOG = Logger.getLogger("com.hazelcast");

    static ParallelBlocked pool() {
        return pool;
    }

    public static void main(String[] args) throws InterruptedException {
        int index = Integer.parseInt(args[0]);
        int workers = Integer.parseInt(args[1]);
        List<String> hosts = Arrays.asList(args[2].split(","));
        int threads = Integer.parseInt(args[3]);
        int bs = Integer.parseInt(args[4]);
        HZ_LOG.setLevel(Level.WARNING);

        // the kernel pool exists and is pre-warmed before the member can receive any task
        long t0 = System.nanoTime();
        pool = new ParallelBlocked(threads);
        Bench.prewarm(pool, bs);
        long t1 = System.nanoTime();
        HazelcastInstance hz = Hazelcast.newHazelcastInstance(memberConfig(index, workers, hosts));
        while (hz.getCluster().getMembers().size() < workers) {
            Thread.sleep(50);
        }
        hz.getMap("A").size(); // makes the cluster assign the partitions to the members
        while (!hz.getPartitionService().isClusterSafe()) {
            Thread.sleep(50);
        }
        long t2 = System.nanoTime();
        Bench.info("worker", index);
        Bench.info("kernel_threads", threads);
        Bench.info("available_processors", Runtime.getRuntime().availableProcessors());
        Bench.info("prewarm_ms", (t1 - t0) / 1_000_000);
        Bench.info("join_ms", (t2 - t1) / 1_000_000);
        Bench.info("jvm_live_threads", ManagementFactory.getThreadMXBean().getThreadCount());
        System.out.println("READY");
        System.out.flush();
    }

    static Config memberConfig(int index, int workers, List<String> hosts) {
        Config cfg = new Config();
        cfg.setClusterName(CLUSTER);
        cfg.setProperty("hazelcast.phone.home.enabled", "false");
        cfg.setProperty("hazelcast.initial.min.cluster.size", String.valueOf(workers));
        cfg.getMemberAttributeConfig().setAttribute("worker", String.valueOf(index));
        NetworkConfig net = cfg.getNetworkConfig();
        net.setPort(5701).setPortAutoIncrement(false);
        JoinConfig join = net.getJoin();
        join.getMulticastConfig().setEnabled(false);
        join.getAutoDetectionConfig().setEnabled(false);
        join.getTcpIpConfig().setEnabled(true).setMembers(hosts);
        for (String name : List.of("A", "B", "C")) {
            // one copy of every entry: no backup copies on other members
            cfg.addMapConfig(new MapConfig(name).setBackupCount(0).setAsyncBackupCount(0));
        }
        return cfg;
    }
}
