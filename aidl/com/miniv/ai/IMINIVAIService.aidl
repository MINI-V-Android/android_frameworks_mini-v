package com.miniv.ai;

import android.os.ParcelFileDescriptor;
import com.miniv.ai.ILLMStreamCallback;
import com.miniv.ai.EyesOnImage;
import com.miniv.ai.EyesOnDetectionResult;
import com.miniv.ai.IEyesOnVlmCallback;

/**
 * MINI-V AI Service AIDL Interface
 */
interface IMINIVAIService {
    // Error codes for createSession()
    const int CREATE_SESSION_ERR_ENGINE_NOT_READY = -101;
    const int CREATE_SESSION_ERR_ALLOC_FAILED = -102;
 
    // Error codes for inferStream()
    const int INFER_ERR_ENGINE_NOT_READY = -201;
    const int INFER_ERR_INVALID_PARAMS = -202;
    const int INFER_ERR_LINK_DEATH_FAILED = -203;
    const int INFER_ERR_UNKNOWN_SESSION = -204;

    /**
     * Check if AI Service is ready
     */
    boolean isReady();

    /**
     * Create a new conversation session.
     *
     * @return Session ID
     *      Negative if failed to create session
     */
    int createSession();
 
    /**
     * Destroy a session and release its resources (cancels any in-flight
     * work first).
     *
     * @return true if the session existed and was destroyed
     */
    boolean destroySession(int sessionId);

    /**
     * Queue an inference request onto the given session. (Default / Auto mode)
     * 
     * @param sessionId Session ID to run inference on
     * @param prompt Input prompt to model
     * @param maxTokens Maximum number of tokens to generate
     * @param callback Callback to receive inference results
     * 
     * @return 0 if queued successfully
     *      Negative otherwise
     */
    int inferStream(int sessionId, String prompt, int maxTokens, ILLMStreamCallback callback);

    /**
     * Queue a Single-Decode inference request (N=1, Real-time immediate streaming).
     */
    int inferStreamSingle(int sessionId, String prompt, int maxTokens, ILLMStreamCallback callback);

    /**
     * Queue a Multi-Decode inference request (N=2, Best-of-N candidate selection).
     */
    int inferStreamMulti(int sessionId, String prompt, int maxTokens, ILLMStreamCallback callback);

    /**
     * Cancel in-flight or queued work for a session.
     * 
     * @param sessionId Session ID to cancel
     */
    void cancel(int sessionId);

    /**
     * Get model info String
     */
    String getModelInfo();

    EyesOnDetectionResult submitEyesOnFrame(String streamId, long frameId, long sourceReadyUs,
            long receivedNs, in ParcelFileDescriptor rgba);

    int inferEyesOnVision(String requestId, String question, int maxTokens,
            in EyesOnImage[] evidence, IEyesOnVlmCallback callback);
    void cancelEyesOnVision(String requestId);
}
