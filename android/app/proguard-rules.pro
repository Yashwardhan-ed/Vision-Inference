# Google AutoValue Memoized extension
-dontwarn com.google.auto.value.extension.memoized.Memoized

# MediaPipe Proguard rules
-keep class com.google.mediapipe.** { *; }
-dontwarn com.google.mediapipe.**

# Protocol Buffers Proguard rules
-keep class com.google.protobuf.** { *; }
-dontwarn com.google.protobuf.**

# Additional rules to suppress build warnings
-keep class com.google.common.flogger.** { *; }
-keepclassmembers class * extends com.google.protobuf.GeneratedMessageLite { *; }
