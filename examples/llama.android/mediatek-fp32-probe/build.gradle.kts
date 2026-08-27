plugins {
    id("com.android.application")
}

android {
    namespace = "com.example.mediatekfp32probe"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.example.mediatekfp32probe"
        minSdk = 29
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
    }
}

dependencies {
    implementation("org.tensorflow:tensorflow-lite:2.16.1")
    implementation("org.tensorflow:tensorflow-lite-gpu-api:2.16.1")
    implementation("org.tensorflow:tensorflow-lite-gpu:2.16.1")
}
