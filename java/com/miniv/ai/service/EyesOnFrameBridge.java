package com.miniv.ai.service;

import android.app.AppGlobals;
import android.content.pm.ApplicationInfo;
import android.os.Binder;
import android.os.IBinder;
import android.os.ParcelFileDescriptor;
import android.os.RemoteException;
import android.os.ServiceManager;
import android.os.UserHandle;
import android.system.ErrnoException;
import android.system.Os;
import android.system.OsConstants;

import com.miniv.ai.EyesOnDetectionResult;

import java.io.FileDescriptor;
import java.io.IOException;

import vendor.miniv.ai.eyeson.EyesOnFrameResult;
import vendor.miniv.ai.eyeson.IEyesOnHal;

final class EyesOnFrameBridge {
    private static final String APP = "org.eyeson.inputbridge";
    private static final String HAL = IEyesOnHal.DESCRIPTOR + "/default";
    private static final int BYTES = 640 * 640 * 4;

    private EyesOnFrameBridge() {}

    static EyesOnDetectionResult submit(String streamId, long frameId, long sourceReadyUs, long receivedNs,
            ParcelFileDescriptor rgba) throws RemoteException {
        try (ParcelFileDescriptor incoming = rgba) {
            requireEyesOnCaller();
            if (incoming == null || streamId == null || !streamId.matches("[0-9a-f]{32}")
                    || frameId <= 0 || sourceReadyUs <= 0 || receivedNs <= 0) {
                throw new IllegalArgumentException("Malformed EyesOn frame");
            }

            IBinder binder = ServiceManager.checkService(HAL);
            if (binder == null) return status(IEyesOnHal.UNAVAILABLE);
            try (ParcelFileDescriptor trustedFrame = copyReadOnly(incoming, BYTES, BYTES)) {
                EyesOnFrameResult result = IEyesOnHal.Stub.asInterface(binder)
                        .detectFrame(streamId, frameId, sourceReadyUs, receivedNs, trustedFrame);
                EyesOnDetectionResult reply = status(result.status);
                reply.streamId = result.streamId;
                reply.frameId = result.frameId;
                reply.inferenceNs = result.inferenceNs;
                reply.boxes = result.boxes;
                return reply;
            }
        } catch (ErrnoException | IOException error) {
            throw new IllegalArgumentException("Cannot transfer EyesOn frame", error);
        }
    }

    static int requireEyesOnCaller() throws RemoteException {
        int uid = Binder.getCallingUid();
        ApplicationInfo app = AppGlobals.getPackageManager().getApplicationInfo(
                APP, 0, UserHandle.getUserId(uid));
        if (app == null || uid != app.uid || !app.isSystemApp()) {
            throw new SecurityException("EyesOn system app required");
        }
        return uid;
    }

    static ParcelFileDescriptor copyReadOnly(ParcelFileDescriptor input, int minimum, int maximum)
            throws IOException, ErrnoException {
        if (input == null) throw new IOException("Missing EyesOn frame buffer");
        FileDescriptor source = input.getFileDescriptor();
        android.system.StructStat info = Os.fstat(source);
        if (!OsConstants.S_ISREG(info.st_mode) || info.st_size < minimum || info.st_size > maximum) {
            throw new IOException("Invalid EyesOn frame length");
        }
        FileDescriptor copy = Os.memfd_create("miniv-eyeson-frame", OsConstants.MFD_CLOEXEC);
        try {
            int bytes = (int) info.st_size;
            byte[] buffer = new byte[Math.min(bytes, 64 * 1024)];
            int offset = 0;
            while (offset < bytes) {
                int count = Os.pread(source, buffer, 0, Math.min(buffer.length, bytes - offset), offset);
                if (count <= 0) throw new IOException("EyesOn frame ended early");
                int written = 0;
                while (written < count) {
                    int step = Os.write(copy, buffer, written, count - written);
                    if (step <= 0) throw new IOException("Could not copy EyesOn frame");
                    written += step;
                }
                offset += count;
            }
            try (ParcelFileDescriptor writable = ParcelFileDescriptor.dup(copy)) {
                FileDescriptor readOnly = Os.open("/proc/self/fd/" + writable.getFd(),
                        OsConstants.O_RDONLY | OsConstants.O_CLOEXEC, 0);
                try {
                    return ParcelFileDescriptor.dup(readOnly);
                } finally {
                    Os.close(readOnly);
                }
            }
        } finally {
            Os.close(copy);
        }
    }

    private static EyesOnDetectionResult status(int code) {
        EyesOnDetectionResult result = new EyesOnDetectionResult();
        result.status = code;
        return result;
    }
}
