package com.hyperdroid.governor;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Intent;
import android.net.VpnService;
import android.os.Build;
import android.os.ParcelFileDescriptor;
import java.io.BufferedReader;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.FileReader;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicLong;
import javax.net.ssl.SSLParameters;
import javax.net.ssl.SSLSocket;
import javax.net.ssl.SSLSocketFactory;

public class HyperDroidVpnService extends VpnService implements Runnable {
    public static volatile boolean running = false;
    public static final AtomicLong queriesHandled = new AtomicLong(0);
    public static final AtomicLong queriesBlocked = new AtomicLong(0);
    public static final AtomicLong cacheHits = new AtomicLong(0);
    public static final AtomicLong dotQueries = new AtomicLong(0);
    public static final AtomicLong udpFallbacks = new AtomicLong(0);
    public static volatile int syncedThreatCount = 0;
    public static volatile String syncMacStatus = "UNSIGNED";
    public static volatile String activeDotUpstream = "1.1.1.1:853 (cloudflare-dns.com)";
    public static volatile String lastDomain = "-";
    public static volatile String lastBeaconTelemetry = "Awaiting DNS samples";
    public static volatile String suspiciousWatchlistSummary = "No suspicious domains recorded yet.";

    private static final String CHANNEL_ID = "hyperdroid_dns_shield";
    private static final int CACHE_MAX = 1024;

    private static final class CacheEntry {
        final byte[] wire;
        final long expireMs;
        CacheEntry(byte[] wire, long expireMs) {
            this.wire = wire;
            this.expireMs = expireMs;
        }
    }

    private final Map<String, CacheEntry> dnsCache =
            new LinkedHashMap<String, CacheEntry>(CACHE_MAX, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<String, CacheEntry> eldest) {
                    return size() > CACHE_MAX;
                }
            };

    private final Object outLock = new Object();
    private final Object dotLockPrimary = new Object();
    private final Object dotLockSecondary = new Object();
    private SSLSocket dotPrimary;
    private SSLSocket dotSecondary;
    private String primaryIp = "1.1.1.1";
    private String primarySni = "cloudflare-dns.com";
    private String secondaryIp = "9.9.9.9";
    private String secondarySni = "dns.quad9.net";

    private ParcelFileDescriptor tunInterface;
    private Thread worker;
    private ExecutorService pool;
    private final double[] intervalRing = new double[16];
    private int ringCount = 0;
    private long lastQueryNs = 0;

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && "STOP".equals(intent.getAction())) {
            stopSelfClean();
            return START_NOT_STICKY;
        }
        startForegroundNotification();
        if (!running) {
            running = true;
            pool = Executors.newFixedThreadPool(4);
            worker = new Thread(this, "HyperDroidDnsVpn45");
            worker.start();
        }
        return START_STICKY;
    }

    private void startForegroundNotification() {
        NotificationManager nm = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
        if (nm != null && Build.VERSION.SDK_INT >= 26) {
            NotificationChannel ch = new NotificationChannel(
                    CHANNEL_ID, "HyperDroid ITSEC DoT Shield", NotificationManager.IMPORTANCE_LOW);
            nm.createNotificationChannel(ch);
        }
        Intent openIntent = new Intent(this, MainActivity.class);
        PendingIntent pi = PendingIntent.getActivity(this, 0, openIntent,
                PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
        Notification.Builder nb = Build.VERSION.SDK_INT >= 26
                ? new Notification.Builder(this, CHANNEL_ID)
                : new Notification.Builder(this);
        Notification n = nb.setContentTitle("HyperDroid v5.0 DoT DNS Shield")
                .setContentText("TLS 1.3 DoT (853) + SWR 1024 + CW-GF128 Sync + SwarBloom")
                .setSmallIcon(android.R.drawable.ic_lock_lock)
                .setContentIntent(pi)
                .setOngoing(true)
                .build();
        startForeground(4001, n);
    }

    private void stopSelfClean() {
        running = false;
        closeQuietly(dotPrimary);
        closeQuietly(dotSecondary);
        dotPrimary = null;
        dotSecondary = null;
        if (pool != null) {
            pool.shutdownNow();
            pool = null;
        }
        try {
            if (tunInterface != null) tunInterface.close();
        } catch (Throwable ignored) {}
        tunInterface = null;
        stopForeground(true);
        stopSelf();
    }

    @Override
    public void onDestroy() {
        stopSelfClean();
        super.onDestroy();
    }

    private void loadPcSniffnetSync() {
        try {
            File dir = getExternalFilesDir(null);
            if (dir == null) return;
            File f = new File(dir, "hyperdroid_threat_sync.txt");
            if (!f.isFile()) return;
            StringBuilder rawDoc = new StringBuilder();
            StringBuilder threats = new StringBuilder();
            int count = 0;
            try (BufferedReader br = new BufferedReader(new FileReader(f))) {
                String line;
                while ((line = br.readLine()) != null) {
                    rawDoc.append(line).append('\n');
                    String t = line.trim();
                    if (t.startsWith("DNS_BEST|")) {
                        String[] p = t.split("\\|");
                        if (p.length >= 2) {
                            String ip = p[1].trim();
                            if ("1.1.1.1".equals(ip)) {
                                primaryIp = "1.1.1.1";
                                primarySni = "cloudflare-dns.com";
                            } else if ("9.9.9.9".equals(ip)) {
                                primaryIp = "9.9.9.9";
                                primarySni = "dns.quad9.net";
                                secondaryIp = "1.1.1.1";
                                secondarySni = "cloudflare-dns.com";
                            } else if ("8.8.8.8".equals(ip)) {
                                primaryIp = "8.8.8.8";
                                primarySni = "dns.google";
                            }
                            activeDotUpstream = primaryIp + ":853 (" + primarySni + ")";
                        }
                    } else if (t.startsWith("THREAT|")) {
                        String[] p = t.split("\\|");
                        if (p.length >= 2 && !p[1].trim().isEmpty()) {
                            threats.append(p[1].trim()).append('\n');
                            count++;
                        }
                    }
                }
            }
            if (NativeEngine.LOADED) {
                String res = NativeEngine.nativeVerifySignedSync(rawDoc.toString());
                if (res != null && !res.isEmpty()) {
                    String[] parts = res.split("\\|");
                    syncMacStatus = parts[0];
                    for (String pt : parts) {
                        if (pt.startsWith("COUNT=")) {
                            try { syncedThreatCount = Integer.parseInt(pt.substring(6)); } catch (Throwable ignored) {}
                        }
                    }
                }
            } else {
                syncMacStatus = "NATIVE_OFFLINE";
                syncedThreatCount = count;
            }
        } catch (Throwable ignored) {}
    }

    @Override
    public void run() {
        loadPcSniffnetSync();
        try {
            Builder b = new Builder();
            b.setSession("HyperDroid v5.0 DoT DNS Guard");
            b.setMtu(1500);
            b.addAddress("10.215.173.1", 32);
            b.addDnsServer("10.215.173.2");
            b.addRoute("10.215.173.2", 32);
            // IPv6 DNS leak guard (optional fallback if carrier rejects IPv6 TUN)
            try {
                b.addAddress("fd00:4859:5045::1", 128);
                b.addDnsServer("fd00:4859:5045::2");
                b.addRoute("fd00:4859:5045::2", 128);
            } catch (Throwable ignored) {}
            try { b.addDisallowedApplication(getPackageName()); } catch (Throwable ignored) {}

            tunInterface = b.establish();
            if (tunInterface == null) {
                running = false;
                return;
            }

            FileInputStream in = new FileInputStream(tunInterface.getFileDescriptor());
            FileOutputStream out = new FileOutputStream(tunInterface.getFileDescriptor());
            byte[] pkt = new byte[2048];

            while (running) {
                int len = in.read(pkt);
                if (len <= 0) {
                    Thread.sleep(4);
                    continue;
                }
                int ver = (pkt[0] >> 4) & 0x0F;
                if (ver == 4) {
                    if (len < 28) continue;
                    int ihl = (pkt[0] & 0x0F) * 4;
                    if ((pkt[9] & 0xFF) != 17 || len < ihl + 8) continue;
                    int dstPort = ((pkt[ihl + 2] & 0xFF) << 8) | (pkt[ihl + 3] & 0xFF);
                    if (dstPort != 53) continue;
                    final byte[] pktCopy = Arrays.copyOf(pkt, len);
                    final int ihlFinal = ihl;
                    submitDnsTask(out, pktCopy, false, ihlFinal);
                } else if (ver == 6) {
                    if (len < 48) continue;
                    if ((pkt[6] & 0xFF) != 17) continue;
                    int dstPort = ((pkt[42] & 0xFF) << 8) | (pkt[43] & 0xFF);
                    if (dstPort != 53) continue;
                    final byte[] pktCopy = Arrays.copyOf(pkt, len);
                    submitDnsTask(out, pktCopy, true, 40);
                }
            }
        } catch (Throwable t) {
            lastBeaconTelemetry = "VPN stopped: " + t.getMessage();
        } finally {
            running = false;
        }
    }

    private void submitDnsTask(final FileOutputStream out, final byte[] pktCopy, final boolean isIpv6, final int ipHdrLen) {
        ExecutorService p = pool;
        if (p == null || p.isShutdown()) {
            handleDnsPacket(out, pktCopy, isIpv6, ipHdrLen);
        } else {
            p.execute(() -> handleDnsPacket(out, pktCopy, isIpv6, ipHdrLen));
        }
    }

    private void handleDnsPacket(FileOutputStream out, byte[] pkt, boolean isIpv6, int ipHdrLen) {
        try {
            int udpOff = ipHdrLen + 8;
            int dnsLen = pkt.length - udpOff;
            if (dnsLen < 12) return;
            byte[] dnsReq = Arrays.copyOfRange(pkt, udpOff, pkt.length);
            String qname = parseDnsQname(dnsReq);
            int qtype = parseDnsQtype(dnsReq);
            if (!qname.isEmpty()) lastDomain = qname;
            recordTimingSample();
            long qNum = queriesHandled.incrementAndGet();

            byte[] dnsResp = null;
            boolean blocked = false;
            if (NativeEngine.LOADED && !qname.isEmpty()) {
                String verdict = NativeEngine.nativeInspectDnsDomain(qname, System.currentTimeMillis());
                if (verdict != null && verdict.startsWith("BLOCK|")) {
                    blocked = true;
                    lastBeaconTelemetry = verdict;
                } else if (verdict != null && (verdict.contains("SUSPECT_DGA") || verdict.contains("PERIODIC_BEACON"))) {
                    lastBeaconTelemetry = verdict;
                }
                if (qNum % 8 == 0 || blocked) {
                    suspiciousWatchlistSummary = NativeEngine.nativeGetSuspiciousDomains();
                }
            } else if (isFallbackBlockedDomain(qname)) {
                blocked = true;
            }

            if (blocked) {
                queriesBlocked.incrementAndGet();
                dnsResp = buildNxDomain(dnsReq);
            } else {
                String cacheKey = qname.toLowerCase(Locale.US) + ":" + qtype;
                dnsResp = lookupCache(cacheKey, dnsReq);
                if (dnsResp != null) {
                    cacheHits.incrementAndGet();
                } else {
                    dnsResp = forwardDotOrUdp(dnsReq);
                    if (dnsResp != null && dnsResp.length >= 12) {
                        storeCache(cacheKey, dnsResp);
                    }
                }
            }
            if (dnsResp == null || dnsResp.length == 0) return;

            byte[] replyPkt = isIpv6
                    ? buildIpv6UdpReply(pkt, dnsResp)
                    : buildIpv4UdpReply(pkt, ipHdrLen, dnsResp);
            if (replyPkt != null) {
                synchronized (outLock) {
                    out.write(replyPkt);
                }
            }
        } catch (Throwable ignored) {}
    }

    private byte[] lookupCache(String key, byte[] req) {
        long now = System.currentTimeMillis();
        synchronized (dnsCache) {
            CacheEntry e = dnsCache.get(key);
            if (e == null) return null;
            if (now >= e.expireMs) {
                // Stale-while-revalidate: serve stale up to +30s while refreshing in background.
                if (now - e.expireMs <= 30_000L && pool != null && !pool.isShutdown()) {
                    final byte[] reqCopy = Arrays.copyOf(req, req.length);
                    pool.execute(() -> {
                        byte[] fresh = forwardDotOrUdp(reqCopy);
                        if (fresh != null && fresh.length >= 12) {
                            storeCache(key, fresh);
                        }
                    });
                } else {
                    dnsCache.remove(key);
                    return null;
                }
            }
            byte[] copy = Arrays.copyOf(e.wire, e.wire.length);
            if (copy.length >= 2 && req.length >= 2) {
                copy[0] = req[0];
                copy[1] = req[1];
            }
            return copy;
        }
    }

    private void storeCache(String key, byte[] resp) {
        int rcode = resp[3] & 0x0F;
        if (rcode != 0) return;
        int ttlSec = extractMinTtl(resp);
        long expire = System.currentTimeMillis() + (ttlSec * 1000L);
        synchronized (dnsCache) {
            dnsCache.put(key, new CacheEntry(Arrays.copyOf(resp, resp.length), expire));
        }
    }

    private static int extractMinTtl(byte[] dns) {
        if (dns.length < 12) return 60;
        int qdCount = ((dns[4] & 0xFF) << 8) | (dns[5] & 0xFF);
        int anCount = ((dns[6] & 0xFF) << 8) | (dns[7] & 0xFF);
        int idx = 12;
        for (int q = 0; q < qdCount; q++) {
            idx = skipDnsName(dns, idx);
            if (idx < 0 || idx + 4 > dns.length) return 60;
            idx += 4;
        }
        int minTtl = 3600;
        boolean found = false;
        for (int a = 0; a < anCount; a++) {
            idx = skipDnsName(dns, idx);
            if (idx < 0 || idx + 10 > dns.length) break;
            long ttl = ((long) (dns[idx + 4] & 0xFF) << 24)
                    | ((long) (dns[idx + 5] & 0xFF) << 16)
                    | ((long) (dns[idx + 6] & 0xFF) << 8)
                    | (dns[idx + 7] & 0xFF);
            int rdLen = ((dns[idx + 8] & 0xFF) << 8) | (dns[idx + 9] & 0xFF);
            idx += 10 + rdLen;
            if (ttl > 0 && ttl < minTtl) minTtl = (int) ttl;
            found = true;
        }
        if (!found) return 60;
        return Math.max(30, Math.min(3600, minTtl));
    }

    private static int skipDnsName(byte[] dns, int start) {
        int idx = start;
        while (idx < dns.length) {
            int len = dns[idx] & 0xFF;
            if (len == 0) return idx + 1;
            if ((len & 0xC0) == 0xC0) return idx + 2;
            idx += 1 + len;
        }
        return -1;
    }

    private byte[] forwardDotOrUdp(byte[] dnsReq) {
        byte[] r = queryDotEndpoint(dnsReq, true);
        if (r != null) {
            dotQueries.incrementAndGet();
            return r;
        }
        r = queryDotEndpoint(dnsReq, false);
        if (r != null) {
            dotQueries.incrementAndGet();
            activeDotUpstream = secondaryIp + ":853 (" + secondarySni + ")";
            return r;
        }
        udpFallbacks.incrementAndGet();
        return forwardProtectedUdp(dnsReq);
    }

    private byte[] queryDotEndpoint(byte[] dnsReq, boolean primary) {
        Object lock = primary ? dotLockPrimary : dotLockSecondary;
        String ip = primary ? primaryIp : secondaryIp;
        String sni = primary ? primarySni : secondarySni;
        synchronized (lock) {
            for (int attempt = 0; attempt < 2; attempt++) {
                try {
                    SSLSocket sock = primary ? dotPrimary : dotSecondary;
                    if (sock == null || sock.isClosed() || !sock.isConnected()) {
                        sock = openProtectedDotSocket(ip, sni);
                        if (primary) dotPrimary = sock;
                        else dotSecondary = sock;
                    }
                    DataOutputStream dos = new DataOutputStream(sock.getOutputStream());
                    dos.writeShort(dnsReq.length);
                    dos.write(dnsReq);
                    dos.flush();

                    DataInputStream dis = new DataInputStream(sock.getInputStream());
                    int respLen = dis.readUnsignedShort();
                    if (respLen < 12 || respLen > 4096) throw new IllegalStateException("Bad DoT len");
                    byte[] resp = new byte[respLen];
                    dis.readFully(resp);
                    return resp;
                } catch (Throwable e) {
                    if (primary) {
                        closeQuietly(dotPrimary);
                        dotPrimary = null;
                    } else {
                        closeQuietly(dotSecondary);
                        dotSecondary = null;
                    }
                }
            }
            return null;
        }
    }

    private SSLSocket openProtectedDotSocket(String ip, String sni) throws Exception {
        Socket raw = new Socket();
        protect(raw);
        raw.setTcpNoDelay(true);
        raw.setSoTimeout(2000);
        raw.connect(new InetSocketAddress(ip, 853), 1800);
        SSLSocketFactory sf = (SSLSocketFactory) SSLSocketFactory.getDefault();
        SSLSocket tls = (SSLSocket) sf.createSocket(raw, sni, 853, true);
        SSLParameters params = tls.getSSLParameters();
        params.setEndpointIdentificationAlgorithm("HTTPS");
        tls.setSSLParameters(params);
        if (Build.VERSION.SDK_INT >= 29) {
            tls.setEnabledProtocols(new String[]{"TLSv1.3", "TLSv1.2"});
        } else {
            tls.setEnabledProtocols(new String[]{"TLSv1.2"});
        }
        tls.setSoTimeout(2200);
        tls.startHandshake();
        return tls;
    }

    private synchronized void recordTimingSample() {
        long now = System.nanoTime();
        if (lastQueryNs != 0) {
            double ms = (now - lastQueryNs) / 1_000_000.0;
            intervalRing[ringCount % intervalRing.length] = ms;
            ringCount++;
            if (NativeEngine.LOADED && ringCount >= 8 && (ringCount % 4 == 0)) {
                int n = Math.min(ringCount, intervalRing.length);
                double[] slice = Arrays.copyOf(intervalRing, n);
                lastBeaconTelemetry = NativeEngine.nativeAnalyzeBeaconTiming(slice);
            }
        }
        lastQueryNs = now;
    }

    private byte[] forwardProtectedUdp(byte[] dnsReq) {
        DatagramSocket sock = null;
        try {
            InetAddress primary = InetAddress.getByName(primaryIp);
            InetAddress secondary = InetAddress.getByName(secondaryIp);
            sock = new DatagramSocket();
            protect(sock);
            sock.setSoTimeout(1200);
            sock.send(new DatagramPacket(dnsReq, dnsReq.length, primary, 53));
            byte[] buf = new byte[1500];
            DatagramPacket resp = new DatagramPacket(buf, buf.length);
            sock.receive(resp);
            return Arrays.copyOf(buf, resp.getLength());
        } catch (Throwable e) {
            try {
                if (sock == null) {
                    sock = new DatagramSocket();
                    protect(sock);
                    sock.setSoTimeout(1200);
                }
                InetAddress secondary = InetAddress.getByName(secondaryIp);
                sock.send(new DatagramPacket(dnsReq, dnsReq.length, secondary, 53));
                byte[] buf = new byte[1500];
                DatagramPacket resp = new DatagramPacket(buf, buf.length);
                sock.receive(resp);
                return Arrays.copyOf(buf, resp.getLength());
            } catch (Throwable ignored) {
                return null;
            }
        } finally {
            if (sock != null) sock.close();
        }
    }

    private static boolean isFallbackBlockedDomain(String d) {
        if (d == null) return false;
        String low = d.toLowerCase(Locale.US);
        return low.contains("doubleclick.net") || low.contains("adservice.google")
                || low.contains("telemetry.") || low.startsWith("ads.");
    }

    private static byte[] buildNxDomain(byte[] req) {
        byte[] r = Arrays.copyOf(req, req.length);
        if (r.length >= 12) {
            r[2] = (byte) (0x81 | (req[2] & 0x01));
            r[3] = (byte) 0x83;
            r[6] = 0; r[7] = 0;
        }
        return r;
    }

    private static String parseDnsQname(byte[] dns) {
        if (dns.length < 13) return "";
        StringBuilder sb = new StringBuilder();
        int idx = 12;
        while (idx < dns.length) {
            int labLen = dns[idx] & 0xFF;
            if (labLen == 0) break;
            if ((labLen & 0xC0) != 0 || idx + 1 + labLen > dns.length) break;
            if (sb.length() > 0) sb.append('.');
            for (int i = 0; i < labLen; i++) {
                sb.append((char) (dns[idx + 1 + i] & 0xFF));
            }
            idx += 1 + labLen;
        }
        return sb.toString();
    }

    private static int parseDnsQtype(byte[] dns) {
        int idx = skipDnsName(dns, 12);
        if (idx < 0 || idx + 2 > dns.length) return 1;
        return ((dns[idx] & 0xFF) << 8) | (dns[idx + 1] & 0xFF);
    }

    private static byte[] buildIpv4UdpReply(byte[] reqPkt, int ihl, byte[] udpPayload) {
        int totalLen = 20 + 8 + udpPayload.length;
        if (totalLen > 2048) return null;
        byte[] out = new byte[totalLen];
        out[0] = 0x45;
        out[2] = (byte) ((totalLen >> 8) & 0xFF);
        out[3] = (byte) (totalLen & 0xFF);
        out[8] = 64;
        out[9] = 17;
        System.arraycopy(reqPkt, 16, out, 12, 4);
        System.arraycopy(reqPkt, 12, out, 16, 4);
        int sum = 0;
        for (int i = 0; i < 20; i += 2) {
            sum += ((out[i] & 0xFF) << 8) | (out[i + 1] & 0xFF);
        }
        while ((sum >> 16) != 0) sum = (sum & 0xFFFF) + (sum >> 16);
        int csum = (~sum) & 0xFFFF;
        out[10] = (byte) ((csum >> 8) & 0xFF);
        out[11] = (byte) (csum & 0xFF);
        out[20] = reqPkt[ihl + 2]; out[21] = reqPkt[ihl + 3];
        out[22] = reqPkt[ihl];     out[23] = reqPkt[ihl + 1];
        int udpLen = 8 + udpPayload.length;
        out[24] = (byte) ((udpLen >> 8) & 0xFF);
        out[25] = (byte) (udpLen & 0xFF);
        System.arraycopy(udpPayload, 0, out, 28, udpPayload.length);
        return out;
    }

    private static byte[] buildIpv6UdpReply(byte[] reqPkt, byte[] udpPayload) {
        int udpLen = 8 + udpPayload.length;
        int totalLen = 40 + udpLen;
        if (totalLen > 2048 || reqPkt.length < 48) return null;
        byte[] out = new byte[totalLen];
        out[0] = 0x60;
        out[4] = (byte) ((udpLen >> 8) & 0xFF);
        out[5] = (byte) (udpLen & 0xFF);
        out[6] = 17; // UDP
        out[7] = 64; // Hop limit
        System.arraycopy(reqPkt, 24, out, 8, 16);  // src <- req dst
        System.arraycopy(reqPkt, 8, out, 24, 16);  // dst <- req src
        out[40] = reqPkt[42]; out[41] = reqPkt[43];
        out[42] = reqPkt[40]; out[43] = reqPkt[41];
        out[44] = (byte) ((udpLen >> 8) & 0xFF);
        out[45] = (byte) (udpLen & 0xFF);
        System.arraycopy(udpPayload, 0, out, 48, udpPayload.length);

        // RFC 8200 mandatory IPv6 UDP pseudo-header checksum
        long sum = 0;
        for (int i = 8; i < 40; i += 2) sum += ((out[i] & 0xFF) << 8) | (out[i + 1] & 0xFF);
        sum += udpLen;
        sum += 17;
        for (int i = 40; i < totalLen; i += 2) {
            int hi = out[i] & 0xFF;
            int lo = (i + 1 < totalLen) ? (out[i + 1] & 0xFF) : 0;
            sum += (hi << 8) | lo;
        }
        while ((sum >> 16) != 0) sum = (sum & 0xFFFF) + (sum >> 16);
        int csum = (int) ((~sum) & 0xFFFF);
        if (csum == 0) csum = 0xFFFF;
        out[46] = (byte) ((csum >> 8) & 0xFF);
        out[47] = (byte) (csum & 0xFF);
        return out;
    }

    private static void closeQuietly(Socket s) {
        if (s != null) {
            try { s.close(); } catch (Throwable ignored) {}
        }
    }
}
