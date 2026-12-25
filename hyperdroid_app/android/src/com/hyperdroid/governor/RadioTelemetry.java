package com.hyperdroid.governor;

import android.app.admin.DevicePolicyManager;
import android.bluetooth.BluetoothAdapter;
import android.bluetooth.BluetoothProfile;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.ApplicationInfo;
import android.content.pm.InstallSourceInfo;
import android.content.pm.PackageInfo;
import android.content.pm.PackageManager;
import android.media.AudioDeviceInfo;
import android.media.AudioManager;
import android.net.ConnectivityManager;
import android.net.LinkProperties;
import android.net.wifi.WifiInfo;
import android.net.wifi.WifiManager;
import android.os.BatteryManager;
import android.os.Build;
import android.os.PowerManager;
import android.provider.Settings;
import android.telephony.CellInfo;
import android.telephony.CellInfoLte;
import android.telephony.CellInfoNr;
import android.telephony.CellSignalStrengthLte;
import android.telephony.CellSignalStrengthNr;
import android.telephony.TelephonyManager;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;

public final class RadioTelemetry {
    private static final HashMap<String, Boolean> seenSsidSafe = new HashMap<>();
    private static final HashMap<String, String> seenSsidBssid = new HashMap<>();

    public static final class Snapshot {
        public int wifiRssi = -127;
        public int wifiLinkMbps = 0;
        public int wifiFreqMhz = 0;
        public String wifiBandLabel = "Disconnected";
        public String wifiSecurityLabel = "Disconnected";
        public boolean wifiSecuritySafe = true;
        public String wifiBssid = "";
        public String wifiSsid = "";
        public boolean evilTwinSuspected = false;
        public int lteRsrp = -140;
        public int lteRsrq = -20;
        public int lteSinr = 0;
        public int nrRsrp = -140;
        public int nrSinr = 0;
        public String dataNetType = "Unknown";
        public double bestDnsMs = 999.0;
        public double bestDnsJitterMs = 0.0;
        public String bestDnsHost = "1.1.1.1";
        public String dnsParetoSummary = "";
        public String privateDnsMode = "off";
        public boolean privDnsOk = false;
        public boolean btA2dpConnected = false;
        public boolean btScoActive = false;
        public String btOutputLabel = "Phone Speaker / Earpiece";
        public float batteryTempC = 32.0f;
        public int batteryPct = 100;
        public float thermalHeadroom = 0.0f;
        public int riskyPermApps = 0;
        public String riskyAppsDetail = "";
        public int accessibilityCount = 0;
        public int notifListenerCount = 0;
        public int deviceAdminCount = 0;
        public int sideloadedCount = 0;
        public boolean adbEnabled = false;
        public boolean adbWifiEnabled = false;
        public String securityPatchDate = "";
        public boolean securityPatchStale = false;
        public String stalkerwareSummary = "";
    }

    private RadioTelemetry() {}

    @SuppressWarnings("deprecation")
    public static Snapshot collect(Context ctx, boolean measureDnsRtt) {
        Snapshot s = new Snapshot();
        try {
            WifiManager wm = (WifiManager) ctx.getApplicationContext().getSystemService(Context.WIFI_SERVICE);
            if (wm != null && wm.isWifiEnabled()) {
                WifiInfo wi = wm.getConnectionInfo();
                if (wi != null && wi.getNetworkId() != -1) {
                    s.wifiRssi = wi.getRssi();
                    s.wifiLinkMbps = wi.getLinkSpeed();
                    s.wifiFreqMhz = wi.getFrequency();
                    s.wifiBssid = wi.getBSSID() != null ? wi.getBSSID() : "";
                    String rawSsid = wi.getSSID() != null ? wi.getSSID().replace("\"", "") : "";
                    s.wifiSsid = "<unknown ssid>".equalsIgnoreCase(rawSsid) ? "" : rawSsid;
                    s.wifiBandLabel = s.wifiFreqMhz >= 5925 ? "6 GHz (Wi-Fi 6E/7)"
                            : (s.wifiFreqMhz >= 4900 ? "5 GHz" : "2.4 GHz");
                    if (Build.VERSION.SDK_INT >= 31) {
                        int sec = wi.getCurrentSecurityType();
                        s.wifiSecurityLabel = wifiSecLabel(sec);
                        s.wifiSecuritySafe = sec != WifiInfo.SECURITY_TYPE_OPEN
                                && sec != WifiInfo.SECURITY_TYPE_WEP
                                && sec != WifiInfo.SECURITY_TYPE_OSEN;
                    } else {
                        s.wifiSecurityLabel = "Legacy API (<31)";
                        s.wifiSecuritySafe = true;
                    }
                    checkEvilTwinDowngrade(s);
                }
            }
        } catch (Throwable ignored) {}

        try {
            TelephonyManager tm = (TelephonyManager) ctx.getSystemService(Context.TELEPHONY_SERVICE);
            if (tm != null) {
                s.dataNetType = dataNetLabel(tm.getDataNetworkType());
                List<CellInfo> cells = tm.getAllCellInfo();
                if (cells != null) {
                    for (CellInfo ci : cells) {
                        if (!ci.isRegistered()) continue;
                        if (ci instanceof CellInfoLte) {
                            CellSignalStrengthLte lte = ((CellInfoLte) ci).getCellSignalStrength();
                            if (Build.VERSION.SDK_INT >= 26) {
                                s.lteRsrp = lte.getRsrp();
                                s.lteRsrq = lte.getRsrq();
                                s.lteSinr = lte.getRssnr();
                            }
                        } else if (Build.VERSION.SDK_INT >= 29 && ci instanceof CellInfoNr) {
                            CellSignalStrengthNr nr = (CellSignalStrengthNr) ((CellInfoNr) ci).getCellSignalStrength();
                            int r = nr.getSsRsrp();
                            if (r != CellInfo.UNAVAILABLE) s.nrRsrp = r;
                            int si = nr.getSsSinr();
                            if (si != CellInfo.UNAVAILABLE) s.nrSinr = si;
                        }
                    }
                }
            }
        } catch (Throwable ignored) {}

        try {
            String pmode = Settings.Global.getString(ctx.getContentResolver(), "private_dns_mode");
            String pspec = Settings.Global.getString(ctx.getContentResolver(), "private_dns_specifier");
            s.privateDnsMode = pmode != null ? pmode + (pspec != null ? " (" + pspec + ")" : "") : "auto/unset";
            s.privDnsOk = "hostname".equalsIgnoreCase(pmode) || "opportunistic".equalsIgnoreCase(pmode);
            if (Build.VERSION.SDK_INT >= 28) {
                ConnectivityManager cm = (ConnectivityManager) ctx.getSystemService(Context.CONNECTIVITY_SERVICE);
                if (cm != null && cm.getActiveNetwork() != null) {
                    LinkProperties lp = cm.getLinkProperties(cm.getActiveNetwork());
                    if (lp != null && lp.isPrivateDnsActive()) {
                        s.privDnsOk = true;
                        String srv = lp.getPrivateDnsServerName();
                        if (srv != null && !srv.isEmpty()) s.privateDnsMode = "DoT Active (" + srv + ")";
                    }
                }
            }
        } catch (Throwable ignored) {}

        try {
            Intent bat = ctx.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if (bat != null) {
                int t = bat.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 300);
                s.batteryTempC = t / 10.0f;
                int lvl = bat.getIntExtra(BatteryManager.EXTRA_LEVEL, 100);
                int scale = bat.getIntExtra(BatteryManager.EXTRA_SCALE, 100);
                s.batteryPct = scale > 0 ? (lvl * 100) / scale : 100;
            }
        } catch (Throwable ignored) {}

        if (Build.VERSION.SDK_INT >= 30) {
            try {
                PowerManager pm = (PowerManager) ctx.getSystemService(Context.POWER_SERVICE);
                if (pm != null) {
                    float hd = pm.getThermalHeadroom(10);
                    if (!Float.isNaN(hd) && !Float.isInfinite(hd)) {
                        s.thermalHeadroom = Math.max(0.0f, Math.min(2.0f, hd));
                    }
                }
            } catch (Throwable ignored) {}
        }

        try {
            AudioManager am = (AudioManager) ctx.getSystemService(Context.AUDIO_SERVICE);
            if (am != null) {
                s.btScoActive = am.isBluetoothScoOn();
                AudioDeviceInfo[] devs = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS);
                for (AudioDeviceInfo d : devs) {
                    int ty = d.getType();
                    if (ty == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP || ty == AudioDeviceInfo.TYPE_BLE_HEADSET) {
                        s.btA2dpConnected = true;
                        s.btOutputLabel = "Bluetooth HD (" + d.getProductName() + ")";
                        break;
                    }
                }
            }
            BluetoothAdapter ba = BluetoothAdapter.getDefaultAdapter();
            if (ba != null && ba.isEnabled()) {
                if (ba.getProfileConnectionState(BluetoothProfile.A2DP) == BluetoothProfile.STATE_CONNECTED) {
                    s.btA2dpConnected = true;
                }
            }
        } catch (Throwable ignored) {}

        if (measureDnsRtt) {
            String[] hosts = {"1.1.1.1", "9.9.9.9", "8.8.8.8"};
            double[] rtts = new double[hosts.length];
            double[] jits = new double[hosts.length];
            boolean[] dotOk = {true, true, true};
            for (int i = 0; i < hosts.length; i++) {
                double p1 = tcpPingMs(hosts[i], 853, 450);
                double p2 = tcpPingMs(hosts[i], 853, 450);
                rtts[i] = Math.min(p1, p2);
                jits[i] = (p1 < 900 && p2 < 900) ? Math.abs(p1 - p2) : 0.0;
                if (rtts[i] < s.bestDnsMs) {
                    s.bestDnsMs = rtts[i];
                    s.bestDnsJitterMs = jits[i];
                    s.bestDnsHost = hosts[i];
                }
            }
            if (NativeEngine.LOADED) {
                s.dnsParetoSummary = NativeEngine.nativeSelectBestDnsPareto(
                        String.join(",", hosts), rtts, jits, dotOk);
            }
        }

        auditAntiStalkerware(ctx, s);
        return s;
    }

    private static synchronized void checkEvilTwinDowngrade(Snapshot s) {
        if (s.wifiSsid.isEmpty()) return;
        Boolean prevSafe = seenSsidSafe.get(s.wifiSsid);
        String prevBssid = seenSsidBssid.get(s.wifiSsid);
        if (prevSafe != null && prevSafe && !s.wifiSecuritySafe) {
            s.evilTwinSuspected = true;
        }
        if (prevBssid != null && !s.wifiBssid.isEmpty() && !prevBssid.equalsIgnoreCase(s.wifiBssid) && !s.wifiSecuritySafe) {
            s.evilTwinSuspected = true;
        }
        seenSsidSafe.put(s.wifiSsid, s.wifiSecuritySafe);
        if (!s.wifiBssid.isEmpty()) seenSsidBssid.put(s.wifiSsid, s.wifiBssid);
    }

    private static void auditAntiStalkerware(Context ctx, Snapshot s) {
        try {
            String acc = Settings.Secure.getString(ctx.getContentResolver(), Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES);
            if (acc != null && !acc.trim().isEmpty()) {
                s.accessibilityCount = acc.split(":").length;
            }
            String nl = Settings.Secure.getString(ctx.getContentResolver(), "enabled_notification_listeners");
            if (nl != null && !nl.trim().isEmpty()) {
                s.notifListenerCount = nl.split(":").length;
            }
            DevicePolicyManager dpm = (DevicePolicyManager) ctx.getSystemService(Context.DEVICE_POLICY_SERVICE);
            if (dpm != null) {
                List<ComponentName> admins = dpm.getActiveAdmins();
                s.deviceAdminCount = admins != null ? admins.size() : 0;
            }
            s.adbEnabled = Settings.Global.getInt(ctx.getContentResolver(), Settings.Global.ADB_ENABLED, 0) == 1;
            s.adbWifiEnabled = Settings.Global.getInt(ctx.getContentResolver(), "adb_wifi_enabled", 0) == 1;
            if (Build.VERSION.SDK_INT >= 23) {
                s.securityPatchDate = Build.VERSION.SECURITY_PATCH;
                try {
                    Date d = new SimpleDateFormat("yyyy-MM-dd", Locale.US).parse(s.securityPatchDate);
                    if (d != null) {
                        long ageDays = (System.currentTimeMillis() - d.getTime()) / 86_400_000L;
                        s.securityPatchStale = ageDays > 180;
                    }
                } catch (Throwable ignored) {}
            }
        } catch (Throwable ignored) {}

        try {
            PackageManager pm = ctx.getPackageManager();
            List<PackageInfo> pkgs = pm.getInstalledPackages(PackageManager.GET_PERMISSIONS);
            StringBuilder sb = new StringBuilder();
            int risky = 0;
            int sideloaded = 0;
            for (PackageInfo p : pkgs) {
                if (p.applicationInfo == null) continue;
                boolean isSystem = (p.applicationInfo.flags & ApplicationInfo.FLAG_SYSTEM) != 0;
                if (isSystem) continue;

                if (Build.VERSION.SDK_INT >= 30) {
                    try {
                        InstallSourceInfo isi = pm.getInstallSourceInfo(p.packageName);
                        String inst = isi.getInstallingPackageName();
                        if (inst == null || (!inst.equals("com.android.vending")
                                && !inst.equals("com.sec.android.app.samsungapps")
                                && !inst.equals("com.amazon.venezia")
                                && !inst.equals(ctx.getPackageName()))) {
                            sideloaded++;
                        }
                    } catch (Throwable ignored) {}
                }

                if (p.requestedPermissions == null) continue;
                int hits = 0;
                for (String perm : p.requestedPermissions) {
                    if ("android.permission.REQUEST_INSTALL_PACKAGES".equals(perm)
                            || "android.permission.SYSTEM_ALERT_WINDOW".equals(perm)
                            || "android.permission.READ_SMS".equals(perm)) {
                        hits++;
                    }
                }
                if (hits >= 2) {
                    risky++;
                    if (risky <= 6) sb.append(p.packageName).append(" (").append(hits).append(" sensitive)\n");
                }
            }
            s.riskyPermApps = risky;
            s.sideloadedCount = sideloaded;
            s.riskyAppsDetail = sb.toString();
            s.stalkerwareSummary = String.format(Locale.US,
                    "Accessibility=%d | NotifListeners=%d | DeviceAdmins=%d | Sideloaded=%d | ADB=%s (WiFi=%s) | Patch=%s%s",
                    s.accessibilityCount, s.notifListenerCount, s.deviceAdminCount, s.sideloadedCount,
                    s.adbEnabled, s.adbWifiEnabled,
                    s.securityPatchDate.isEmpty() ? "n/a" : s.securityPatchDate,
                    s.securityPatchStale ? " [STALE]" : "");
        } catch (Throwable ignored) {}
    }

    private static double tcpPingMs(String host, int port, int timeoutMs) {
        long t0 = System.nanoTime();
        try (Socket sock = new Socket()) {
            sock.connect(new InetSocketAddress(host, port), timeoutMs);
            return (System.nanoTime() - t0) / 1_000_000.0;
        } catch (Throwable e) {
            return 999.0;
        }
    }

    private static String wifiSecLabel(int sec) {
        switch (sec) {
            case WifiInfo.SECURITY_TYPE_OPEN: return "OPEN (INSECURE)";
            case WifiInfo.SECURITY_TYPE_WEP: return "WEP (INSECURE)";
            case WifiInfo.SECURITY_TYPE_OSEN: return "OSEN (INSECURE)";
            case WifiInfo.SECURITY_TYPE_PSK: return "WPA2-PSK";
            case WifiInfo.SECURITY_TYPE_SAE: return "WPA3-SAE";
            case WifiInfo.SECURITY_TYPE_EAP: return "WPA2/3-Enterprise";
            case WifiInfo.SECURITY_TYPE_OWE: return "OWE Enhanced Open";
            default: return "Type=" + sec;
        }
    }

    private static String dataNetLabel(int ty) {
        switch (ty) {
            case TelephonyManager.NETWORK_TYPE_LTE: return "4G LTE";
            case 20: return "5G NR";
            case TelephonyManager.NETWORK_TYPE_HSPAP:
            case TelephonyManager.NETWORK_TYPE_HSPA: return "3G HSPA";
            default: return "NetType=" + ty;
        }
    }
}
