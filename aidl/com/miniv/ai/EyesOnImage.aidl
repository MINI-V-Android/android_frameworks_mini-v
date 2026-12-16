package com.miniv.ai;

import android.os.ParcelFileDescriptor;

parcelable EyesOnImage {
    String streamId;
    long frameId;
    ParcelFileDescriptor jpeg;
}
