plugins {
    id("com.android.application")
}

android {
    namespace = "com.example.mediatekattentionprobe"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.example.mediatekattentionprobe"
        minSdk = 29
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
    }
}

dependencies {
    implementation("org.tensorflow:tensorflow-lite:2.16.1")
}
