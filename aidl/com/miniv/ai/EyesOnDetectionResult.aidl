package com.miniv.ai;

parcelable EyesOnDetectionResult {
    int status;
    String streamId;
    long frameId;
    long inferenceNs;
    float[] boxes;
}
