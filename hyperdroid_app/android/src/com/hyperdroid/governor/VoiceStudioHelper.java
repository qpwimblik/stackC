package com.hyperdroid.governor;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.media.AudioAttributes;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.AudioTrack;
import android.media.MediaRecorder;
import android.media.audiofx.AcousticEchoCanceler;
import android.media.audiofx.AutomaticGainControl;
import android.media.audiofx.NoiseSuppressor;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;

public final class VoiceStudioHelper {
    private static final String WAV_NAME = "hyperdroid_voice_master.wav";

    private VoiceStudioHelper() {}

    public static String runVoiceMasterTest(Context ctx) {
        final int rate = 16000;
        short[] samples = new short[rate];
        boolean usedMic = false;
        String fxInfo = "";

        if (ctx.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            int minBuf = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
            AudioRecord rec = null;
            NoiseSuppressor ns = null;
            AcousticEchoCanceler aec = null;
            AutomaticGainControl agc = null;
            try {
                rec = new AudioRecord(MediaRecorder.AudioSource.VOICE_COMMUNICATION, rate,
                        AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, Math.max(minBuf, samples.length * 2));
                if (rec.getState() == AudioRecord.STATE_INITIALIZED) {
                    int sid = rec.getAudioSessionId();
                    if (NoiseSuppressor.isAvailable()) {
                        ns = NoiseSuppressor.create(sid);
                        if (ns != null) ns.setEnabled(true);
                    }
                    if (AcousticEchoCanceler.isAvailable()) {
                        aec = AcousticEchoCanceler.create(sid);
                        if (aec != null) aec.setEnabled(true);
                    }
                    if (AutomaticGainControl.isAvailable()) {
                        agc = AutomaticGainControl.create(sid);
                        if (agc != null) agc.setEnabled(true);
                    }
                    fxInfo = "HW_FX(NS=" + (ns != null) + ",AEC=" + (aec != null) + ",AGC=" + (agc != null) + ") | ";
                    rec.startRecording();
                    int read = rec.read(samples, 0, samples.length);
                    rec.stop();
                    if (read > 1000) usedMic = true;
                }
            } catch (Throwable ignored) {
            } finally {
                if (ns != null) ns.release();
                if (aec != null) aec.release();
                if (agc != null) agc.release();
                if (rec != null) rec.release();
            }
        }

        if (!usedMic) {
            for (int i = 0; i < samples.length; i++) {
                double t = (double) i / rate;
                double v = 0.25 * Math.sin(2.0 * Math.PI * 220.0 * t)
                        + 0.14 * Math.sin(2.0 * Math.PI * 2900.0 * t)
                        + 0.03 * Math.sin(2.0 * Math.PI * 42.0 * t);
                samples[i] = (short) Math.max(-32767, Math.min(32767, v * 32767.0));
            }
        }

        String prefix = (usedMic ? "SRC=LIVE_MIC_VOICE_COMM | " : "SRC=SYNTH_VOICE_REF | ") + fxInfo;
        String dspRes = NativeEngine.LOADED
                ? NativeEngine.nativeMasterVoicePcm16(samples, rate)
                : "Native ARM64 DSP offline";

        boolean saved = writeWav(new File(ctx.getCacheDir(), WAV_NAME), samples, rate);
        return prefix + dspRes + " | SavedWAV=" + saved;
    }

    public static String playLastMastered(Context ctx) {
        File wav = new File(ctx.getCacheDir(), WAV_NAME);
        if (!wav.isFile() || wav.length() <= 44) {
            return "No mastered WAV yet. Tap 'Run Voice Studio' first.";
        }
        AudioTrack track = null;
        try (FileInputStream fis = new FileInputStream(wav)) {
            byte[] hdr = new byte[44];
            if (fis.read(hdr) != 44) return "Invalid WAV header.";
            int pcmLen = (int) (wav.length() - 44);
            byte[] pcm = new byte[pcmLen];
            int got = 0;
            while (got < pcmLen) {
                int n = fis.read(pcm, got, pcmLen - got);
                if (n <= 0) break;
                got += n;
            }
            int rate = 16000;
            int minBuf = AudioTrack.getMinBufferSize(rate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT);
            track = new AudioTrack.Builder()
                    .setAudioAttributes(new AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                            .build())
                    .setAudioFormat(new AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(rate)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                            .build())
                    .setBufferSizeInBytes(Math.max(minBuf, got))
                    .setTransferMode(AudioTrack.MODE_STATIC)
                    .build();
            track.write(pcm, 0, got);
            track.play();
            Thread.sleep(1050);
            track.stop();
            return "Playback complete (" + got + " bytes @ 16kHz mono).";
        } catch (Throwable t) {
            return "Playback error: " + t.getMessage();
        } finally {
            if (track != null) track.release();
        }
    }

    private static boolean writeWav(File out, short[] pcm, int rate) {
        int dataLen = pcm.length * 2;
        byte[] hdr = new byte[44];
        hdr[0] = 'R'; hdr[1] = 'I'; hdr[2] = 'F'; hdr[3] = 'F';
        putLe32(hdr, 4, 36 + dataLen);
        hdr[8] = 'W'; hdr[9] = 'A'; hdr[10] = 'V'; hdr[11] = 'E';
        hdr[12] = 'f'; hdr[13] = 'm'; hdr[14] = 't'; hdr[15] = ' ';
        putLe32(hdr, 16, 16);
        putLe16(hdr, 20, 1); // PCM
        putLe16(hdr, 22, 1); // mono
        putLe32(hdr, 24, rate);
        putLe32(hdr, 28, rate * 2);
        putLe16(hdr, 32, 2);
        putLe16(hdr, 34, 16);
        hdr[36] = 'd'; hdr[37] = 'a'; hdr[38] = 't'; hdr[39] = 'a';
        putLe32(hdr, 40, dataLen);
        try (FileOutputStream fos = new FileOutputStream(out)) {
            fos.write(hdr);
            byte[] buf = new byte[dataLen];
            for (int i = 0; i < pcm.length; i++) {
                buf[i * 2] = (byte) (pcm[i] & 0xFF);
                buf[i * 2 + 1] = (byte) ((pcm[i] >> 8) & 0xFF);
            }
            fos.write(buf);
            return true;
        } catch (Throwable e) {
            return false;
        }
    }

    private static void putLe32(byte[] b, int off, int v) {
        b[off] = (byte) (v & 0xFF);
        b[off + 1] = (byte) ((v >> 8) & 0xFF);
        b[off + 2] = (byte) ((v >> 16) & 0xFF);
        b[off + 3] = (byte) ((v >> 24) & 0xFF);
    }

    private static void putLe16(byte[] b, int off, int v) {
        b[off] = (byte) (v & 0xFF);
        b[off + 1] = (byte) ((v >> 8) & 0xFF);
    }
}
