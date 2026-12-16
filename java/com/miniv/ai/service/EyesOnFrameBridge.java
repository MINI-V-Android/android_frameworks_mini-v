package com.miniv.ai.service;

import android.app.AppGlobals;
import android.content.pm.ApplicationInfo;
import android.os.Binder;
import android.os.Bundle;
import android.os.IBinder;
import android.os.ParcelFileDescriptor;
import android.os.RemoteException;
import android.os.ServiceManager;
import android.os.UserHandle;
import android.system.ErrnoException;
import android.system.Os;
import android.system.OsConstants;

import java.io.FileDescriptor;
import java.io.IOException;

import vendor.miniv.ai.eyeson.EyesOnFrameResult;
import vendor.miniv.ai.eyeson.IEyesOnHal;

final class EyesOnFrameBridge {
    private static final String APP = "org.eyeson.inputbridge";
    private static final String HAL = IEyesOnHal.DESCRIPTOR + "/default";
    private static final int BYTES = 640 * 640 * 4;

    private EyesOnFrameBridge() {}

    static Bundle submit(String streamId, long frameId, long sourceReadyUs, long receivedNs,
            ParcelFileDescriptor rgba) throws RemoteException {
        try (ParcelFileDescriptor incoming = rgba) {
            int uid = Binder.getCallingUid();
            ApplicationInfo app = AppGlobals.getPackageManager().getApplicationInfo(
                    APP, 0, UserHandle.getUserId(uid));
            if (app == null || uid != app.uid || !app.isSystemApp()) {
                throw new SecurityException("EyesOn system app required");
            }
            if (incoming == null || streamId == null || !streamId.matches("[0-9a-f]{32}")
                    || frameId <= 0 || sourceReadyUs <= 0 || receivedNs <= 0) {
                throw new IllegalArgumentException("Malformed EyesOn frame");
            }

            IBinder binder = ServiceManager.checkService(HAL);
            if (binder == null) return status(IEyesOnHal.UNAVAILABLE);
            FileDescriptor source = incoming.getFileDescriptor();
            android.system.StructStat info = Os.fstat(source);
            if (!OsConstants.S_ISREG(info.st_mode) || info.st_size != BYTES) {
                throw new IllegalArgumentException("Expected 640x640 RGBA frame");
            }

            FileDescriptor copy = Os.memfd_create("miniv-eyeson-frame", OsConstants.MFD_CLOEXEC);
            try {
                byte[] buffer = new byte[64 * 1024];
                int offset = 0;
                while (offset < BYTES) {
                    int count = Os.pread(source, buffer, 0, Math.min(buffer.length, BYTES - offset), offset);
                    if (count <= 0) throw new IOException("RGBA frame ended early");
                    int written = 0;
                    while (written < count) {
                        int step = Os.write(copy, buffer, written, count - written);
                        if (step <= 0) throw new IOException("Could not copy RGBA frame");
                        written += step;
                    }
                    offset += count;
                }
                try (ParcelFileDescriptor writable = ParcelFileDescriptor.dup(copy)) {
                    FileDescriptor readOnly = Os.open("/proc/self/fd/" + writable.getFd(),
                            OsConstants.O_RDONLY | OsConstants.O_CLOEXEC, 0);
                    try (ParcelFileDescriptor trustedFrame = ParcelFileDescriptor.dup(readOnly)) {
                        EyesOnFrameResult result = IEyesOnHal.Stub.asInterface(binder)
                                .detectFrame(streamId, frameId, sourceReadyUs, receivedNs, trustedFrame);
                        Bundle reply = status(result.status);
                        reply.putString("stream_id", result.streamId);
                        reply.putLong("frame_id", result.frameId);
                        reply.putLong("inference_ns", result.inferenceNs);
                        reply.putFloatArray("boxes", result.boxes);
                        return reply;
                    } finally {
                        Os.close(readOnly);
                    }
                }
            } finally {
                Os.close(copy);
            }
        } catch (ErrnoException | IOException error) {
            throw new IllegalArgumentException("Cannot transfer EyesOn frame", error);
        }
    }

    private static Bundle status(int code) {
        Bundle result = new Bundle();
        result.putInt("status", code);
        return result;
    }
}
