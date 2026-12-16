package com.miniv.ai;

oneway interface IEyesOnVlmCallback {
    void onToken(String requestId, String token);
    void onComplete(String requestId);
    void onError(String requestId, String reason);
}
