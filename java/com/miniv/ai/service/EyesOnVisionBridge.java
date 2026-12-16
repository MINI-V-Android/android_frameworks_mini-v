package com.miniv.ai.service;

import android.os.IBinder;
import android.os.ParcelFileDescriptor;
import android.os.RemoteException;
import android.os.ServiceManager;
import android.system.ErrnoException;
import android.util.Log;

import com.miniv.ai.EyesOnImage;
import com.miniv.ai.IEyesOnVlmCallback;

import java.io.IOException;
import java.util.concurrent.ConcurrentHashMap;

import vendor.miniv.ai.IMiniVAiHal;
import vendor.miniv.ai.IMiniVVlmCallback;
import vendor.miniv.ai.MiniVImage;

final class EyesOnVisionBridge {
    private static final String TAG = "EyesOnVLM";
    private static final String HAL = IMiniVAiHal.DESCRIPTOR + "/default";
    private static final int MAX_JPEG = 1024 * 1024;
    private static final ConcurrentHashMap<String, Request> REQUESTS = new ConcurrentHashMap<>();

    private EyesOnVisionBridge() {}

    private static final class Request extends IMiniVVlmCallback.Stub
            implements IBinder.DeathRecipient {
        final String id;
        final int uid;
        final IMiniVAiHal hal;
        final IEyesOnVlmCallback target;

        Request(String id, int uid, IMiniVAiHal hal, IEyesOnVlmCallback target) {
            this.id = id;
            this.uid = uid;
            this.hal = hal;
            this.target = target;
        }

        boolean finish() {
            if (!REQUESTS.remove(id, this)) return false;
            try {
                target.asBinder().unlinkToDeath(this, 0);
            } catch (java.util.NoSuchElementException ignored) {
                // The callback may have disconnected before linkToDeath completed.
            }
            return true;
        }

        @Override
        public int getInterfaceVersion() { return IMiniVVlmCallback.VERSION; }

        @Override
        public String getInterfaceHash() { return IMiniVVlmCallback.HASH; }

        @Override
        public void binderDied() {
            if (!finish()) return;
            try {
                hal.cancelMultimodal(id);
            } catch (RemoteException ignored) {
                Log.w(TAG, "query=" + id + " status=vendor_disconnected");
            }
        }

        @Override
        public void onToken(String requestId, String token) throws RemoteException {
            if (id.equals(requestId) && REQUESTS.get(id) == this) {
                try {
                    target.onToken(id, token);
                } catch (RemoteException error) {
                    binderDied();
                }
            }
        }

        @Override
        public void onComplete(String requestId) throws RemoteException {
            if (id.equals(requestId) && finish()) target.onComplete(id);
        }

        @Override
        public void onError(String requestId, String reason) throws RemoteException {
            if (id.equals(requestId) && finish()) target.onError(id, reason);
        }
    }

    static int submit(String requestId, String question, int maxTokens, EyesOnImage[] evidence,
            IEyesOnVlmCallback callback) throws RemoteException {
        MiniVImage[] trusted = new MiniVImage[2];
        try {
            int uid = EyesOnFrameBridge.requireEyesOnCaller();
            if (requestId == null || !requestId.matches("[a-f0-9]{32}") ||
                    question == null || question.isBlank() || question.length() > 2048 ||
                    maxTokens <= 0 || maxTokens > 192 || callback == null ||
                    evidence == null || evidence.length < 1 || evidence.length > 2) {
                return IMiniVAiHal.VLM_INVALID;
            }
            IBinder binder = ServiceManager.checkService(HAL);
            if (binder == null) return IMiniVAiHal.INFER_ERR_ENGINE_NOT_READY;
            IMiniVAiHal hal = IMiniVAiHal.Stub.asInterface(binder);
            if (hal.getInterfaceVersion() < 2) return IMiniVAiHal.INFER_ERR_ENGINE_NOT_READY;

            trusted = new MiniVImage[evidence.length];
            for (int index = 0; index < evidence.length; index++) {
                EyesOnImage image = evidence[index];
                if (image == null || image.streamId == null || !image.streamId.matches("[a-f0-9]{32}")
                        || image.frameId <= 0) return IMiniVAiHal.VLM_INVALID;
                MiniVImage item = new MiniVImage();
                item.streamId = image.streamId;
                item.frameId = image.frameId;
                item.jpeg = EyesOnFrameBridge.copyReadOnly(image.jpeg, 4, MAX_JPEG);
                trusted[index] = item;
            }

            Request request = new Request(requestId, uid, hal, callback);
            if (REQUESTS.putIfAbsent(requestId, request) != null) return IMiniVAiHal.VLM_BUSY;
            try {
                callback.asBinder().linkToDeath(request, 0);
                int accepted = hal.inferMultimodalStream(requestId, question, maxTokens, trusted, request);
                if (accepted != 0) request.finish();
                else if (REQUESTS.get(requestId) != request) hal.cancelMultimodal(requestId);
                return accepted;
            } catch (RemoteException error) {
                request.finish();
                throw error;
            }
        } catch (IOException | ErrnoException error) {
            return IMiniVAiHal.VLM_INVALID;
        } finally {
            if (evidence != null) for (EyesOnImage item : evidence) if (item != null) close(item.jpeg);
            for (MiniVImage item : trusted) if (item != null) close(item.jpeg);
        }
    }

    static void cancel(String requestId) throws RemoteException {
        int uid = EyesOnFrameBridge.requireEyesOnCaller();
        if (requestId == null) return;
        Request request = REQUESTS.get(requestId);
        if (request != null && request.uid == uid && request.finish()) {
            request.hal.cancelMultimodal(requestId);
        }
    }

    private static void close(ParcelFileDescriptor fd) {
        if (fd == null) return;
        try {
            fd.close();
        } catch (IOException ignored) {
            Log.w(TAG, "Could not close an evidence descriptor");
        }
    }
}
