package com.hyperdroid.governor;

import android.Manifest;
import android.app.Activity;
import android.app.ActivityManager;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.VpnService;
import android.net.wifi.WifiManager;
import android.os.Build;
import android.os.Bundle;
import android.provider.Settings;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import java.security.KeyStore;
import java.security.SecureRandom;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import javax.crypto.Cipher;
import javax.crypto.KeyGenerator;
import javax.crypto.SecretKey;
import javax.crypto.spec.GCMParameterSpec;

public class MainActivity extends Activity {
    private static final int REQ_VPN = 4002;
    private static final int REQ_PERMS = 4003;
    private static final String KS_ALIAS = "HyperDroidVaultKeyV45";

    private int activeTab = 0;
    private final String[] tabNames = {"DASH", "RADIO", "CALL/BT", "ITSEC", "SEC"};
    private final Button[] tabButtons = new Button[5];

    private TextView headerStatus;
    private TextView bodyText;
    private LinearLayout actionRow;

    private WifiManager.WifiLock callWifiLock;
    private boolean callLockActive = false;
    private String lastAuditRaw = "";
    private String lastVoiceResult = "Tap 'Run Voice Studio' to master 16kHz voice & save WAV.";
    private String lastVaultResult = "Tap 'Run ITSEC AEAD/Shamir/Keystore Proof' to verify ARM64 crypto.";
    private String lastM14Proof = "Tap 'Run M1-M4 ARM64 Proof' to verify UDU^T / MaxSAT / Tropical / S^3.";
    private RadioTelemetry.Snapshot lastSnap = new RadioTelemetry.Snapshot();

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        buildUi();
        requestNeededPermissions();
        refreshAll(true);
    }

    @Override
    protected void onDestroy() {
        releaseCallWifiLock();
        super.onDestroy();
    }

    private void requestNeededPermissions() {
        List<String> want = new ArrayList<>();
        want.add(Manifest.permission.ACCESS_FINE_LOCATION);
        want.add(Manifest.permission.READ_PHONE_STATE);
        want.add(Manifest.permission.RECORD_AUDIO);
        if (Build.VERSION.SDK_INT >= 31) want.add(Manifest.permission.BLUETOOTH_CONNECT);
        if (Build.VERSION.SDK_INT >= 33) want.add(Manifest.permission.POST_NOTIFICATIONS);
        List<String> missing = new ArrayList<>();
        for (String p : want) {
            if (checkSelfPermission(p) != PackageManager.PERMISSION_GRANTED) missing.add(p);
        }
        if (!missing.isEmpty()) {
            requestPermissions(missing.toArray(new String[0]), REQ_PERMS);
        }
    }

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#0B101B"));
        root.setPadding(24, 36, 24, 24);

        TextView title = new TextView(this);
        title.setText("HYPERDROID GOVERNOR v5.0");
        title.setTextColor(Color.parseColor("#38BDF8"));
        title.setTextSize(19f);
        title.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        root.addView(title);

        headerStatus = new TextView(this);
        headerStatus.setTextColor(Color.parseColor("#94A3B8"));
        headerStatus.setTextSize(11.5f);
        headerStatus.setTypeface(Typeface.MONOSPACE);
        headerStatus.setPadding(0, 4, 0, 14);
        root.addView(headerStatus);

        LinearLayout tabBar = new LinearLayout(this);
        tabBar.setOrientation(LinearLayout.HORIZONTAL);
        for (int i = 0; i < tabNames.length; i++) {
            final int idx = i;
            Button b = makeStyledButton(tabNames[i], "#1E293B", "#E2E8F0");
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            lp.setMargins(4, 0, 4, 0);
            b.setLayoutParams(lp);
            b.setTextSize(11f);
            b.setOnClickListener(v -> {
                activeTab = idx;
                renderActiveTab();
            });
            tabButtons[i] = b;
            tabBar.addView(b);
        }
        root.addView(tabBar);

        actionRow = new LinearLayout(this);
        actionRow.setOrientation(LinearLayout.VERTICAL);
        actionRow.setPadding(0, 14, 0, 10);
        root.addView(actionRow);

        ScrollView scroll = new ScrollView(this);
        scroll.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        bodyText = new TextView(this);
        bodyText.setTextColor(Color.parseColor("#E2E8F0"));
        bodyText.setTextSize(12.2f);
        bodyText.setTypeface(Typeface.MONOSPACE);
        bodyText.setBackground(makeCardBg("#111827", "#1F2937"));
        bodyText.setPadding(20, 20, 20, 20);
        bodyText.setLineSpacing(4f, 1.15f);
        scroll.addView(bodyText);
        root.addView(scroll);

        setContentView(root);
    }

    private void refreshAll(boolean probeDns) {
        new Thread(() -> {
            RadioTelemetry.Snapshot snap = RadioTelemetry.collect(this, probeDns);
            boolean thermalOk = snap.batteryTempC < 40.5f && (snap.thermalHeadroom <= 0.0f || snap.thermalHeadroom < 0.85f);
            boolean batteryOk = snap.batteryPct >= 25;
            // Fixed security bug: never treat strong RSSI on open/WEP Wi-Fi as safe!
            boolean wpaSafe = snap.wifiSecuritySafe && !snap.evilTwinSuspected;
            int stalkerScore = snap.riskyPermApps + (snap.evilTwinSuspected ? 1 : 0);
            String audit = NativeEngine.LOADED
                    ? NativeEngine.nativeAuditSummaryV50(
                            snap.wifiRssi, snap.wifiLinkMbps, snap.wifiFreqMhz,
                            snap.lteRsrp, snap.lteRsrq, snap.lteSinr,
                            snap.nrRsrp, snap.nrSinr,
                            snap.bestDnsMs, snap.thermalHeadroom,
                            snap.privDnsOk, wpaSafe, snap.evilTwinSuspected,
                            thermalOk, batteryOk, snap.btA2dpConnected,
                            stalkerScore, snap.adbEnabled || snap.adbWifiEnabled,
                            HyperDroidVpnService.syncedThreatCount)
                    : "NATIVE_ERR: " + NativeEngine.LOAD_ERR;
            runOnUiThread(() -> {
                lastSnap = snap;
                lastAuditRaw = audit;
                renderActiveTab();
            });
        }).start();
    }

    private void renderActiveTab() {
        for (int i = 0; i < tabButtons.length; i++) {
            tabButtons[i].setBackground(makeCardBg(
                    i == activeTab ? "#0284C7" : "#1E293B",
                    i == activeTab ? "#38BDF8" : "#334155"));
        }

        ActivityManager am = (ActivityManager) getSystemService(ACTIVITY_SERVICE);
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        if (am != null) am.getMemoryInfo(mi);
        long freeMb = mi.availMem / (1024L * 1024L);
        long totMb = mi.totalMem / (1024L * 1024L);

        headerStatus.setText(String.format(Locale.US,
                "%s (%s) | RAM %d/%d MB | Temp %.1fC (%d%%) | Native=%s",
                Build.MODEL, Build.SUPPORTED_ABIS[0], freeMb, totMb,
                lastSnap.batteryTempC, lastSnap.batteryPct,
                NativeEngine.LOADED ? "ARM64-v5.0" : "ERR"));

        actionRow.removeAllViews();
        if (activeTab == 0) {
            addActionBtn("REFRESH FULL HARDWARE + RF AUDIT", "#0369A1", v -> refreshAll(true));
            addActionBtn("RUN M1-M4 ARM64 PROOF (UDU^T / MAXSAT / S^3)", "#4338CA", v -> runM14Proof());
            addActionBtn(callLockActive ? "DISABLE CALL LOW-LATENCY WIFI LOCK" : "ENABLE CALL LOW-LATENCY WIFI LOCK",
                    callLockActive ? "#B45309" : "#0F766E", v -> toggleCallWifiLock());
            long totalQ = HyperDroidVpnService.queriesHandled.get();
            long hits = HyperDroidVpnService.cacheHits.get();
            double hitPct = totalQ > 0 ? (100.0 * hits) / totalQ : 0.0;
            bodyText.setText(
                    "=== SYSTEM & CALL EQUILIBRIUM (v5.0) ===\n"
                    + "Device       : " + Build.MANUFACTURER + " " + Build.MODEL + " (Android " + Build.VERSION.RELEASE + ")\n"
                    + "RAM Free     : " + freeMb + " / " + totMb + " MB\n"
                    + "Battery/Heat : " + lastSnap.batteryPct + "% | " + lastSnap.batteryTempC + " C | Headroom="
                    + String.format(Locale.US, "%.2f", lastSnap.thermalHeadroom) + "\n"
                    + "Wi-Fi Sec    : " + lastSnap.wifiBandLabel + " | " + lastSnap.wifiSecurityLabel + "\n"
                    + "Call Wi-Fi   : " + (callLockActive ? "WIFI_MODE_FULL_LOW_LATENCY ACTIVE" : "Standard OS scheduling") + "\n"
                    + "DoT Shield   : " + (HyperDroidVpnService.running
                            ? String.format(Locale.US, "ACTIVE (q=%d, cache=%.0f%%, blk=%d, sync=%d [%s])",
                                    totalQ, hitPct, HyperDroidVpnService.queriesBlocked.get(),
                                    HyperDroidVpnService.syncedThreatCount, HyperDroidVpnService.syncMacStatus)
                            : "STOPPED") + "\n"
                    + "M1-M4 Proof  : " + lastM14Proof + "\n\n"
                    + "=== RUST ARM64 v5.0 NATIVE AUDIT (UDU^T + MaxSAT + HyperSAT) ===\n"
                    + lastAuditRaw
            );
        } else if (activeTab == 1) {
            addActionBtn("BENCHMARK SWAR21 PARETO DoT DNS + RF", "#0369A1", v -> refreshAll(true));
            addActionBtn("OPEN ANDROID PRIVATE DNS SETTINGS", "#1E293B",
                    v -> openSettingsSafe(Settings.ACTION_WIRELESS_SETTINGS));
            addActionBtn("OPEN WI-FI CALLING / MOBILE SETTINGS", "#1E293B",
                    v -> openSettingsSafe(Settings.ACTION_NETWORK_OPERATOR_SETTINGS));
            bodyText.setText(
                    "=== WI-FI 6/6E/7, 4G LTE & 5G NR DIAGNOSTICS ===\n"
                    + "Wi-Fi Band   : " + lastSnap.wifiBandLabel + " | " + lastSnap.wifiSecurityLabel + "\n"
                    + "Wi-Fi Signal : " + lastSnap.wifiRssi + " dBm @ " + lastSnap.wifiFreqMhz + " MHz (" + lastSnap.wifiLinkMbps + " Mbps)\n"
                    + "BSSID        : " + (lastSnap.wifiBssid.isEmpty() ? "-" : lastSnap.wifiBssid)
                    + (lastSnap.evilTwinSuspected ? " [EVIL-TWIN ALERT!]" : "") + "\n"
                    + "Cellular     : " + lastSnap.dataNetType + "\n"
                    + "4G LTE       : RSRP=" + lastSnap.lteRsrp + " dBm | RSRQ=" + lastSnap.lteRsrq + " dB | SINR=" + lastSnap.lteSinr + " dB\n"
                    + "5G NR        : RSRP=" + lastSnap.nrRsrp + " dBm | SINR=" + lastSnap.nrSinr + " dB\n"
                    + "Best DoT DNS : " + lastSnap.bestDnsHost + " (" + String.format(Locale.US, "%.1f ms, jit %.1f ms", lastSnap.bestDnsMs, lastSnap.bestDnsJitterMs) + ")\n"
                    + "SWAR21 Pareto: " + (lastSnap.dnsParetoSummary.isEmpty() ? "Tap Benchmark" : lastSnap.dnsParetoSummary) + "\n"
                    + "Private DNS  : " + lastSnap.privateDnsMode + "\n\n"
                    + "=== LINUCB HANDOVER VERDICT ===\n"
                    + lastAuditRaw
            );
        } else if (activeTab == 2) {
            addActionBtn("RUN VOICE STUDIO ARM64 DSP TEST", "#0F766E", v -> runVoiceTest());
            addActionBtn("PLAY LAST MASTERED VOICE WAV", "#1D4ED8", v -> playVoiceWav());
            addActionBtn("OPEN BLUETOOTH SETTINGS", "#1E293B",
                    v -> openSettingsSafe(Settings.ACTION_BLUETOOTH_SETTINGS));
            bodyText.setText(
                    "=== BLUETOOTH & VOICE CALL STUDIO (v4.5) ===\n"
                    + "Audio Output : " + lastSnap.btOutputLabel + "\n"
                    + "A2DP HD Ready: " + lastSnap.btA2dpConnected + " | Call SCO Active: " + lastSnap.btScoActive + "\n"
                    + "Call Wi-Fi Q : " + (callLockActive ? "LOW-LATENCY LOCKED" : "Tap DASH -> Enable Call Lock before calls") + "\n\n"
                    + "DSP Pipeline (in-place writeback + WAV save):\n"
                    + "- Android HW NoiseSuppressor + AEC + AGC hooks\n"
                    + "- 80Hz 2nd-order Butterworth HPF + 3kHz EQ + 6.5kHz De-Esser + Soft Limiter\n\n"
                    + lastVoiceResult
            );
        } else if (activeTab == 3) {
            addActionBtn(HyperDroidVpnService.running ? "STOP LOCAL DoT DNS SHIELD VPN" : "START LOCAL DoT DNS SHIELD VPN",
                    HyperDroidVpnService.running ? "#B91C1C" : "#047857", v -> toggleDnsVpn());
            addActionBtn("RUN ITSEC AEAD / PMULL / SHAMIR / KEYSTORE", "#4338CA", v -> runItSecProof());
            bodyText.setText(
                    "=== DoT DNS SHIELD & ITSEC VAULT (v4.5) ===\n"
                    + "VPN Shield   : " + (HyperDroidVpnService.running ? "RUNNING (IPv4+IPv6 DoT 853)" : "IDLE") + "\n"
                    + "DoT Upstream : " + HyperDroidVpnService.activeDotUpstream + "\n"
                    + "Queries      : total=" + HyperDroidVpnService.queriesHandled.get()
                    + " | cacheHits=" + HyperDroidVpnService.cacheHits.get()
                    + " | blocked=" + HyperDroidVpnService.queriesBlocked.get() + "\n"
                    + "Transport    : DoT=" + HyperDroidVpnService.dotQueries.get()
                    + " | UDP_Fallback=" + HyperDroidVpnService.udpFallbacks.get()
                    + " | PC_Sync=" + HyperDroidVpnService.syncedThreatCount
                    + " | SyncMAC=" + HyperDroidVpnService.syncMacStatus + "\n"
                    + "Last Domain  : " + HyperDroidVpnService.lastDomain + "\n"
                    + "Guard Status : " + HyperDroidVpnService.lastBeaconTelemetry + "\n\n"
                    + "=== TOP SUSPICIOUS DOMAINS (SwarBloom + DGA + Beacon) ===\n"
                    + HyperDroidVpnService.suspiciousWatchlistSummary + "\n\n"
                    + "=== CHACHA20-20 + PMULL GF(2^128) + SHAMIR + KEYSTORE ===\n"
                    + lastVaultResult
            );
        } else {
            addActionBtn("RE-SCAN APPS, STALKERWARE & POSTURE", "#0369A1", v -> refreshAll(false));
            addActionBtn("OPEN SECURITY / DEVELOPER SETTINGS", "#1E293B",
                    v -> openSettingsSafe(Settings.ACTION_SECURITY_SETTINGS));
            bodyText.setText(
                    "=== ANTI-STALKERWARE & PERSISTENCE AUDIT (v4.5) ===\n"
                    + "Wi-Fi Trust  : " + lastSnap.wifiSecurityLabel + " | EvilTwin=" + lastSnap.evilTwinSuspected + "\n"
                    + "Private DNS  : " + lastSnap.privateDnsMode + " (ok=" + lastSnap.privDnsOk + ")\n"
                    + "Thermal/Batt : " + lastSnap.batteryTempC + " C | " + lastSnap.batteryPct + "% | Headroom="
                    + String.format(Locale.US, "%.2f", lastSnap.thermalHeadroom) + "\n"
                    + "Persistence  : " + lastSnap.stalkerwareSummary + "\n"
                    + "High-Risk 3P : " + lastSnap.riskyPermApps + " non-system apps hold >=2 sensitive permissions\n\n"
                    + (lastSnap.riskyAppsDetail.isEmpty() ? "No multi-risk non-system apps flagged.\n" : lastSnap.riskyAppsDetail)
                    + (lastSnap.adbEnabled || lastSnap.adbWifiEnabled
                            ? "\n[WARN] USB/Wireless Debugging is ON. Disable when leaving trusted LANs."
                            : "\nDebugging exposure: CLEAN (ADB off).")
            );
        }
    }

    private void addActionBtn(String label, String hexBg, View.OnClickListener listener) {
        Button b = makeStyledButton(label, hexBg, "#F8FAFC");
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.setMargins(0, 0, 0, 8);
        b.setLayoutParams(lp);
        b.setOnClickListener(listener);
        actionRow.addView(b);
    }

    private Button makeStyledButton(String text, String hexBg, String hexFg) {
        Button b = new Button(this);
        b.setText(text);
        b.setTextColor(Color.parseColor(hexFg));
        b.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        b.setTextSize(11.8f);
        b.setPadding(16, 16, 16, 16);
        b.setGravity(Gravity.CENTER);
        b.setBackground(makeCardBg(hexBg, "#334155"));
        return b;
    }

    private GradientDrawable makeCardBg(String fillHex, String strokeHex) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(Color.parseColor(fillHex));
        gd.setCornerRadius(14f);
        gd.setStroke(2, Color.parseColor(strokeHex));
        return gd;
    }

    private void toggleCallWifiLock() {
        try {
            WifiManager wm = (WifiManager) getApplicationContext().getSystemService(WIFI_SERVICE);
            if (!callLockActive && wm != null) {
                int mode = Build.VERSION.SDK_INT >= 29
                        ? WifiManager.WIFI_MODE_FULL_LOW_LATENCY : WifiManager.WIFI_MODE_FULL_HIGH_PERF;
                callWifiLock = wm.createWifiLock(mode, "HyperDroid:CallQoS");
                callWifiLock.setReferenceCounted(false);
                callWifiLock.acquire();
                callLockActive = true;
            } else {
                releaseCallWifiLock();
            }
        } catch (Throwable ignored) {}
        renderActiveTab();
    }

    private void releaseCallWifiLock() {
        try {
            if (callWifiLock != null && callWifiLock.isHeld()) callWifiLock.release();
        } catch (Throwable ignored) {}
        callLockActive = false;
    }

    private void toggleDnsVpn() {
        if (HyperDroidVpnService.running) {
            Intent stop = new Intent(this, HyperDroidVpnService.class);
            stop.setAction("STOP");
            startService(stop);
            HyperDroidVpnService.running = false;
            renderActiveTab();
            return;
        }
        Intent prep = VpnService.prepare(this);
        if (prep != null) {
            startActivityForResult(prep, REQ_VPN);
        } else {
            onActivityResult(REQ_VPN, RESULT_OK, null);
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_VPN && resultCode == RESULT_OK) {
            Intent i = new Intent(this, HyperDroidVpnService.class);
            if (Build.VERSION.SDK_INT >= 26) startForegroundService(i);
            else startService(i);
            bodyText.postDelayed(this::renderActiveTab, 350);
        }
    }

    private boolean verifyAndroidKeystoreGcmWrap(byte[] secret32) {
        try {
            KeyStore ks = KeyStore.getInstance("AndroidKeyStore");
            ks.load(null);
            SecretKey key;
            if (ks.containsAlias(KS_ALIAS)) {
                key = (SecretKey) ks.getKey(KS_ALIAS, null);
            } else {
                KeyGenerator kg = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore");
                kg.init(new KeyGenParameterSpec.Builder(
                        KS_ALIAS, KeyProperties.PURPOSE_ENCRYPT | KeyProperties.PURPOSE_DECRYPT)
                        .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                        .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                        .setKeySize(256)
                        .build());
                key = kg.generateKey();
            }
            Cipher enc = Cipher.getInstance("AES/GCM/NoPadding");
            enc.init(Cipher.ENCRYPT_MODE, key);
            byte[] iv = enc.getIV();
            byte[] wrapped = enc.doFinal(secret32);

            Cipher dec = Cipher.getInstance("AES/GCM/NoPadding");
            dec.init(Cipher.DECRYPT_MODE, key, new GCMParameterSpec(128, iv));
            byte[] unwrapped = dec.doFinal(wrapped);
            boolean ok = Arrays.equals(secret32, unwrapped);
            Arrays.fill(unwrapped, (byte) 0);
            return ok;
        } catch (Throwable ignored) {
            return false;
        }
    }

    private void runItSecProof() {
        new Thread(() -> {
            byte[] seed64 = new byte[64];
            new SecureRandom().nextBytes(seed64);
            boolean ksOk = verifyAndroidKeystoreGcmWrap(Arrays.copyOfRange(seed64, 0, 32));
            byte[] payload = ("HyperDroid_v45_SecretKeyMaterial_" + System.currentTimeMillis()).getBytes();
            String res = NativeEngine.LOADED
                    ? NativeEngine.nativeRunItSecVaultProof(seed64, payload)
                    : "Native ARM64 core not loaded: " + NativeEngine.LOAD_ERR;
            Arrays.fill(seed64, (byte) 0);
            String full = "AndroidKeystore_AES256GCM=" + ksOk + " | " + res;
            runOnUiThread(() -> {
                lastVaultResult = full;
                renderActiveTab();
            });
        }).start();
    }

    private void runM14Proof() {
        new Thread(() -> {
            String res = NativeEngine.LOADED
                    ? NativeEngine.nativeRunM14Arm64Proof()
                    : "Native ARM64 core not loaded: " + NativeEngine.LOAD_ERR;
            runOnUiThread(() -> {
                lastM14Proof = res;
                renderActiveTab();
            });
        }).start();
    }

    private void runVoiceTest() {
        new Thread(() -> {
            String res = VoiceStudioHelper.runVoiceMasterTest(this);
            runOnUiThread(() -> {
                lastVoiceResult = res;
                renderActiveTab();
            });
        }).start();
    }

    private void playVoiceWav() {
        new Thread(() -> {
            String res = VoiceStudioHelper.playLastMastered(this);
            runOnUiThread(() -> {
                lastVoiceResult = res + "\n" + lastVoiceResult;
                renderActiveTab();
            });
        }).start();
    }

    private void openSettingsSafe(String action) {
        try {
            startActivity(new Intent(action));
        } catch (Throwable t) {
            try { startActivity(new Intent(Settings.ACTION_SETTINGS)); } catch (Throwable ignored) {}
        }
    }
}
