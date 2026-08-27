pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "LlamaAndroid"
include(":app")
include(":llama")
include(":mediatek-fp32-probe")
include(":mediatek-int4-probe")
include(":mediatek-attention-probe")
