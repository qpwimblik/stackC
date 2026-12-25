package com.hyperdroid.governor;

public final class NativeEngine {
    public static final boolean LOADED;
    public static final String LOAD_ERR;

    static {
        boolean ok = false;
        String err = "";
        try {
            System.loadLibrary("hyperdroid");
            ok = true;
        } catch (Throwable t) {
            err = t.getMessage() != null ? t.getMessage() : t.toString();
        }
        LOADED = ok;
        LOAD_ERR = err;
    }

    private NativeEngine() {}

    public static native String nativeAuditSummary(
            int wifiRssi,
            int wifiLinkMbps,
            int wifiFreqMhz,
            int lteRsrp,
            int lteRsrq,
            int lteSinr,
            double dnsMs,
            boolean privDnsOk,
            boolean wpaSafe,
            boolean thermalOk,
            boolean btHd
    );

    public static native String nativeAuditSummaryV45(
            int wifiRssi,
            int wifiLinkMbps,
            int wifiFreqMhz,
            int lteRsrp,
            int lteRsrq,
            int lteSinr,
            int nrRsrp,
            int nrSinr,
            double dnsMs,
            float thermalHeadroom,
            boolean privDnsOk,
            boolean wpaSafe,
            boolean evilTwin,
            boolean thermalOk,
            boolean batteryOk,
            boolean btHd,
            int stalkerRiskCount,
            boolean adbEnabled,
            int syncedThreats
    );

    public static native String nativeRunItSecVaultProof(byte[] seed64, byte[] payload);

    public static native String nativeAnalyzeBeaconTiming(double[] intervalsMs);

    public static native String nativeInspectDnsDomain(String domain, long nowMs);

    public static native int nativeLoadThreatWatchlist(String newlineList);

    public static native String nativeGetSuspiciousDomains();

    public static native String nativeSelectBestDnsPareto(
            String csvHosts,
            double[] rtts,
            double[] jitters,
            boolean[] dotCapable
    );

    public static native String nativeMasterVoicePcm16(short[] pcm, int sampleRate);

    public static native String nativeAuditSummaryV50(
            int wifiRssi,
            int wifiLinkMbps,
            int wifiFreqMhz,
            int lteRsrp,
            int lteRsrq,
            int lteSinr,
            int nrRsrp,
            int nrSinr,
            double dnsMs,
            float thermalHeadroom,
            boolean privDnsOk,
            boolean wpaSafe,
            boolean evilTwin,
            boolean thermalOk,
            boolean batteryOk,
            boolean btHd,
            int stalkerRiskCount,
            boolean adbEnabled,
            int syncedThreats
    );

    public static native String nativeVerifySignedSync(String rawContent);

    public static native String nativeRunM14Arm64Proof();
}
