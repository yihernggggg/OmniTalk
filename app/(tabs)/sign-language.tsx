import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Animated,
  Pressable,
  SafeAreaView,
  ScrollView,
  StyleSheet,
  View,
} from 'react-native';
import { CameraType, CameraView, useCameraPermissions } from 'expo-camera';
import { AccessibilityControls } from '@/components/AccessibilityControls';
import { ThemedText } from '@/components/themed-text';
import { useTextToSpeech } from '@/hooks/useTextToSpeech';
import { useAccessibility } from '@/state/AppContext';
import { SIGN_VIDEO_WS_URL } from '@/constants/api';

// ─── Types ───────────────────────────────────────────────────────────────────
type DetectedSign = { id: string; text: string; gesture: string; confidence: number; timestamp: number };

// Frame capture settings
const FRAME_INTERVAL_MS = 150; // Send a frame every 150ms (~7 FPS) for better temporal resolution
const FRAME_QUALITY = 0.4; // JPEG quality (lower = smaller payload = faster)

// ─── Font size helper ────────────────────────────────────────────────────────
function getAccessibleFontSize(fontSize: string): number {
  switch (fontSize) {
    case 'small': return 13;
    case 'medium': return 15;
    case 'large': return 19;
    case 'extra-large': return 25;
    default: return 15;
  }
}

// ─── Detected Text Item ──────────────────────────────────────────────────────
function DetectedItem({
  item,
  isLatest,
  highContrast,
  fontSize,
}: {
  item: DetectedSign;
  isLatest: boolean;
  highContrast: boolean;
  fontSize: number;
}) {
  const time = new Date(item.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  const fadeAnim = useRef(new Animated.Value(isLatest ? 0 : 1)).current;
  const slideAnim = useRef(new Animated.Value(isLatest ? 10 : 0)).current;

  useEffect(() => {
    if (isLatest) {
      Animated.parallel([
        Animated.timing(fadeAnim, { toValue: 1, duration: 300, useNativeDriver: true }),
        Animated.timing(slideAnim, { toValue: 0, duration: 300, useNativeDriver: true }),
      ]).start();
    }
  }, [isLatest, fadeAnim, slideAnim]);

  return (
    <Animated.View
      style={[
        styles.detectedItem,
        isLatest && styles.detectedItemLatest,
        highContrast && styles.detectedItemHighContrast,
        { opacity: fadeAnim, transform: [{ translateY: slideAnim }] },
      ]}
    >
      <View style={styles.detectedDot} />
      <View style={styles.detectedContent}>
        <ThemedText
          style={[
            styles.detectedText,
            { fontSize, lineHeight: fontSize * 1.47 },
            highContrast && styles.highContrastText,
          ]}
        >
          {item.text}
        </ThemedText>
        <ThemedText style={[styles.detectedTime, highContrast && styles.highContrastMuted]}>
          {time}
        </ThemedText>
      </View>
    </Animated.View>
  );
}

// ─── Main Screen ─────────────────────────────────────────────────────────────
export default function SignLanguageScreen() {
  const [permission, requestPermission] = useCameraPermissions();
  const [facing, setFacing] = useState<CameraType>('front');
  const [isDetecting, setIsDetecting] = useState(false);
  const [detectedSigns, setDetectedSigns] = useState<DetectedSign[]>([]);
  const [partialSentence, setPartialSentence] = useState('');
  const [connectionStatus, setConnectionStatus] = useState<'idle' | 'connecting' | 'connected' | 'error'>('idle');
  const cameraRef = useRef<CameraView>(null);

  // WebSocket ref for /sign/video
  const wsRef = useRef<WebSocket | null>(null);
  const frameIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const signIdRef = useRef(0);

  const { settings, updateSettings } = useAccessibility();
  const tts = useTextToSpeech({ autoSpeak: false });
  const [showSettings, setShowSettings] = useState(false);

  const fullText = detectedSigns.map(d => d.text).join('. ');

  // ── Connect / disconnect WebSocket to backend /sign/video ──
  const connectWs = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    setConnectionStatus('connecting');
    const ws = new WebSocket(`${SIGN_VIDEO_WS_URL}/video`);

    ws.onopen = () => {
      console.log('Sign WS: connected');
      setConnectionStatus('connected');
      ws.send(JSON.stringify({ type: 'init', clientId: 'mobile-client', language: 'ASL' }));
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        console.log('Sign WS received:', msg.type, msg.gesture, msg.confidence, msg.sentence);

        if (msg.type === 'gesture') {
          // Update partial sentence indicator
          if (msg.sentence) {
            setPartialSentence(msg.sentence);
          }

          // Sentence finalized (pause detected) — add to transcript
          if (msg.sentenceFinal && msg.sentence) {
            const newSign: DetectedSign = {
              id: `sign-${signIdRef.current++}`,
              text: msg.sentence,
              gesture: 'sentence',
              confidence: msg.confidence ?? 0,
              timestamp: Date.now(),
            };
            setDetectedSigns((prev: DetectedSign[]) => [...prev.slice(-49), newSign]);
            setPartialSentence('');
          }
        }
      } catch {
        // ignore parse errors
      }
    };

    ws.onerror = (e) => {
      console.log('Sign WS error:', e);
      setConnectionStatus('error');
    };
    ws.onclose = (e) => {
      console.log('Sign WS closed:', e.code, e.reason);
      setConnectionStatus('idle');
      wsRef.current = null;
    };

    wsRef.current = ws;
  }, []);

  const disconnectWs = useCallback(() => {
    if (frameIntervalRef.current) {
      clearInterval(frameIntervalRef.current);
      frameIntervalRef.current = null;
    }
    wsRef.current?.close();
    wsRef.current = null;
  }, []);

  // ── Frame capture loop ──
  const startFrameCapture = useCallback(() => {
    if (frameIntervalRef.current) return;

    frameIntervalRef.current = setInterval(() => {
      if (!cameraRef.current || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;

      const ws = wsRef.current;
      cameraRef.current.takePictureAsync({
        quality: FRAME_QUALITY,
        base64: true,
        skipProcessing: true,
      }).then((photo: any) => {
        if (photo?.base64 && ws.readyState === WebSocket.OPEN) {
          console.log('Sign: sending frame, base64 length:', photo.base64.length);
          ws.send(JSON.stringify({
            type: 'frame',
            clientId: 'mobile-client',
            frameId: `f_${Date.now()}`,
            data: photo.base64,
            language: 'ASL',
          }));
        } else {
          console.log('Sign: takePictureAsync returned', photo ? 'no base64' : 'null');
        }
      }).catch((err: any) => {
        console.log('Sign: frame capture error:', err?.message || err);
      });
    }, FRAME_INTERVAL_MS);
  }, []);

  const stopFrameCapture = useCallback(() => {
    if (frameIntervalRef.current) {
      clearInterval(frameIntervalRef.current);
      frameIntervalRef.current = null;
    }
  }, []);

  // ── Toggle detection: connect → start capturing, or stop → disconnect ──
  const toggleDetection = useCallback(() => {
    if (isDetecting) {
      stopFrameCapture();
      disconnectWs();
      setIsDetecting(false);
    } else {
      connectWs();
      setIsDetecting(true);
    }
  }, [isDetecting, connectWs, disconnectWs, stopFrameCapture]);

  // Start frame capture once WebSocket is connected
  useEffect(() => {
    if (isDetecting && connectionStatus === 'connected') {
      startFrameCapture();
    }
  }, [isDetecting, connectionStatus, startFrameCapture]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      stopFrameCapture();
      disconnectWs();
    };
  }, [stopFrameCapture, disconnectWs]);

  const toggleFacing = useCallback(() => {
    setFacing(current => (current === 'back' ? 'front' : 'back'));
  }, []);

  const speakText = useCallback(async () => {
    if (!fullText.trim()) return;

    if (tts.isSpeaking) {
      await tts.stop();
      return;
    }

    tts.speak(fullText);
  }, [fullText, tts]);

  const clearText = useCallback(() => {
    tts.stop();
    setDetectedSigns([]);
    setPartialSentence('');
  }, [tts]);

  // Auto-read new detections when TTS is enabled
  const lastReadId = useRef<string>('');
  useEffect(() => {
    if (!settings.ttsEnabled || detectedSigns.length === 0) return;
    const latest = detectedSigns[detectedSigns.length - 1];
    if (latest.id !== lastReadId.current) {
      lastReadId.current = latest.id;
      tts.speakSegment(latest.text, 'Sign Language');
    }
  }, [detectedSigns, settings.ttsEnabled]);

  // ── Permission states ──
  if (!permission) {
    return (
      <SafeAreaView style={styles.safeArea}>
        <View style={styles.permissionContainer}>
          <ThemedText style={styles.permissionText}>Requesting camera permission...</ThemedText>
        </View>
      </SafeAreaView>
    );
  }

  if (!permission.granted) {
    return (
      <SafeAreaView style={styles.safeArea}>
        <View style={styles.permissionContainer}>
          <View style={styles.permissionCard}>
            <ThemedText style={styles.permissionIcon}>{'\uD83D\uDCF7'}</ThemedText>
            <ThemedText style={styles.permissionTitle}>Camera Access Needed</ThemedText>
            <ThemedText style={styles.permissionDescription}>
              We need camera access to detect sign language gestures and convert them to text.
            </ThemedText>
            <Pressable
              style={({ pressed }) => [styles.permissionButton, pressed && styles.permissionButtonPressed]}
              onPress={requestPermission}
            >
              <ThemedText style={styles.permissionButtonText}>Grant Access</ThemedText>
            </Pressable>
          </View>
        </View>
      </SafeAreaView>
    );
  }

  const accessibleFontSize = getAccessibleFontSize(settings.fontSize);

  return (
    <SafeAreaView style={[styles.safeArea, settings.highContrast && styles.safeAreaHighContrast]}>
      <View style={[styles.container, settings.highContrast && styles.containerHighContrast]}>
        {/* ── Header ── */}
        <View style={[styles.header, settings.highContrast && styles.headerHighContrast]}>
          <View>
            <ThemedText style={styles.headerTitle}>Sign Language</ThemedText>
            <ThemedText style={styles.headerSub}>
              {connectionStatus === 'connected' ? 'Connected to backend' :
               connectionStatus === 'connecting' ? 'Connecting...' :
               connectionStatus === 'error' ? 'Connection failed' :
               'Ready to detect'}
            </ThemedText>
          </View>
          <View style={[styles.statusBadge, isDetecting ? styles.statusBadgeActive : styles.statusBadgeIdle]}>
            <View style={[styles.statusDot, isDetecting ? styles.statusDotActive : styles.statusDotIdle]} />
            <ThemedText style={[styles.statusLabel, isDetecting ? styles.statusLabelActive : styles.statusLabelIdle]}>
              {isDetecting ? 'DETECTING' : 'READY'}
            </ThemedText>
          </View>
        </View>

        {/* ── Camera Section ── */}
        <View style={styles.cameraSection}>
          <View style={styles.cameraWrapper}>
            <CameraView ref={cameraRef} style={styles.camera} facing={facing}>
              {/* Overlay */}
              <View style={styles.cameraOverlay}>
                {/* Detection status */}
                {isDetecting && (
                  <View style={styles.detectingBanner}>
                    <View style={styles.detectingPulse} />
                    <ThemedText style={styles.detectingText}>Detecting signs...</ThemedText>
                  </View>
                )}

                {/* Hand guide */}
                <View style={styles.handGuide}>
                  <View style={styles.handGuideFrame} />
                  <ThemedText style={styles.handGuideText}>Position hands here</ThemedText>
                </View>

                {/* Camera controls */}
                <View style={styles.cameraControls}>
                  <Pressable
                    style={({ pressed }) => [styles.cameraBtn, pressed && styles.cameraBtnPressed]}
                    onPress={toggleFacing}
                  >
                    <ThemedText style={styles.cameraBtnText}>{'\uD83D\uDD04'}</ThemedText>
                  </Pressable>

                  <Pressable
                    style={({ pressed }) => [
                      styles.detectBtn,
                      isDetecting && styles.detectBtnActive,
                      pressed && styles.detectBtnPressed,
                    ]}
                    onPress={toggleDetection}
                  >
                    <View style={[styles.detectBtnInner, isDetecting && styles.detectBtnInnerActive]} />
                  </Pressable>

                  <View style={styles.cameraBtnPlaceholder} />
                </View>
              </View>
            </CameraView>
          </View>
        </View>

        {/* ── Transcript Section ── */}
        <View style={styles.transcriptSection}>
          <View style={styles.transcriptHeader}>
            <ThemedText style={styles.transcriptTitle}>Detected Text</ThemedText>
            <ThemedText style={styles.transcriptCount}>
              {detectedSigns.length} {detectedSigns.length === 1 ? 'sentence' : 'sentences'}
            </ThemedText>
          </View>

          <ScrollView
            style={styles.transcriptScroll}
            contentContainerStyle={styles.transcriptList}
            showsVerticalScrollIndicator={false}
          >
            {detectedSigns.length === 0 && !partialSentence ? (
              <View style={styles.emptyState}>
                <ThemedText style={styles.emptyIcon}>{'\uD83E\uDD1F'}</ThemedText>
                <ThemedText style={styles.emptyText}>
                  Start detection and begin signing to see text appear here
                </ThemedText>
              </View>
            ) : (
              <>
                {detectedSigns.map((item, index) => (
                  <DetectedItem
                    key={item.id}
                    item={item}
                    isLatest={index === detectedSigns.length - 1 && !partialSentence}
                    highContrast={settings.highContrast}
                    fontSize={accessibleFontSize}
                  />
                ))}
                {partialSentence ? (
                  <View style={[styles.detectedItem, styles.partialSentence, settings.highContrast && styles.detectedItemHighContrast]}>
                    <View style={styles.partialDot} />
                    <View style={styles.detectedContent}>
                      <ThemedText
                        style={[
                          styles.detectedText,
                          styles.partialText,
                          { fontSize: accessibleFontSize, lineHeight: accessibleFontSize * 1.47 },
                          settings.highContrast && styles.highContrastText,
                        ]}
                      >
                        {partialSentence}...
                      </ThemedText>
                    </View>
                  </View>
                ) : null}
              </>
            )}
          </ScrollView>

          {/* Action buttons */}
          <View style={styles.actionBar}>
            <Pressable
              style={({ pressed }) => [
                styles.speakBtn,
                tts.isSpeaking && styles.speakBtnActive,
                pressed && styles.speakBtnPressed,
              ]}
              onPress={speakText}
            >
              <ThemedText style={styles.speakBtnIcon}>
                {tts.isSpeaking ? '\uD83D\uDD07' : '\uD83D\uDD0A'}
              </ThemedText>
              <ThemedText style={[styles.speakBtnText, tts.isSpeaking && styles.speakBtnTextActive]}>
                {tts.isSpeaking ? 'Stop' : 'Speak All'}
              </ThemedText>
            </Pressable>

            <Pressable
              style={({ pressed }) => [styles.clearBtn, pressed && styles.clearBtnPressed]}
              onPress={clearText}
            >
              <ThemedText style={styles.clearBtnText}>Clear</ThemedText>
            </Pressable>

            <Pressable
              style={({ pressed }) => [styles.settingsBtn, pressed && styles.settingsBtnPressed]}
              onPress={() => setShowSettings(!showSettings)}
              accessibilityLabel={showSettings ? "Close settings" : "Open accessibility settings"}
              accessibilityRole="button"
            >
              <ThemedText style={styles.settingsBtnIcon}>⚙</ThemedText>
            </Pressable>
          </View>
        </View>

        {/* ── Accessibility Settings Modal ── */}
        {showSettings && (
          <View
            style={styles.settingsModal}
            accessibilityViewIsModal={true}
            accessibilityLabel="Accessibility settings modal"
          >
            <Pressable
              style={styles.settingsBackdrop}
              onPress={() => setShowSettings(false)}
              accessibilityLabel="Close settings"
              accessibilityRole="button"
            />
            <View style={styles.settingsContent}>
              <View style={styles.settingsHeader}>
                <ThemedText style={styles.settingsTitle}>Settings</ThemedText>
                <Pressable
                  onPress={() => setShowSettings(false)}
                  style={styles.settingsCloseBtn}
                  accessibilityLabel="Close settings"
                  accessibilityRole="button"
                >
                  <ThemedText style={styles.settingsCloseBtnText}>✕</ThemedText>
                </Pressable>
              </View>
              <ScrollView style={styles.settingsScroll}>
                <AccessibilityControls
                  settings={settings}
                  onSettingsChange={updateSettings}
                />
              </ScrollView>
            </View>
          </View>
        )}
      </View>
    </SafeAreaView>
  );
}

// ─── Styles ──────────────────────────────────────────────────────────────────
const styles = StyleSheet.create({
  safeArea: { flex: 1, backgroundColor: '#FFFFFF' },
  safeAreaHighContrast: { backgroundColor: '#000000' },
  container: { flex: 1, backgroundColor: '#F8FAFC' },
  containerHighContrast: { backgroundColor: '#000000' },

  // Header
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 20,
    paddingTop: 12,
    paddingBottom: 14,
    backgroundColor: '#FFFFFF',
    borderBottomWidth: 1,
    borderBottomColor: '#E2E8F0',
  },
  headerHighContrast: { backgroundColor: '#111111', borderBottomColor: '#333333' },
  headerTitle: { fontSize: 22, fontWeight: '700', color: '#0F172A', letterSpacing: 0.3 },
  headerSub: { fontSize: 13, color: '#94A3B8', marginTop: 2, fontWeight: '500' },

  statusBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 14,
    paddingVertical: 6,
    borderRadius: 20,
    gap: 7,
  },
  statusBadgeIdle: { backgroundColor: '#F1F5F9' },
  statusBadgeActive: { backgroundColor: '#ECFDF5' },
  statusDot: { width: 8, height: 8, borderRadius: 4 },
  statusDotIdle: { backgroundColor: '#94A3B8' },
  statusDotActive: { backgroundColor: '#059669' },
  statusLabel: { fontSize: 11, fontWeight: '800', letterSpacing: 1 },
  statusLabelIdle: { color: '#94A3B8' },
  statusLabelActive: { color: '#059669' },

  // Camera
  cameraSection: {
    paddingHorizontal: 16,
    paddingVertical: 12,
    backgroundColor: '#FFFFFF',
    borderBottomWidth: 1,
    borderBottomColor: '#E2E8F0',
  },
  cameraWrapper: {
    height: 280,
    borderRadius: 16,
    overflow: 'hidden',
    backgroundColor: '#000000',
  },
  camera: {
    flex: 1,
  },
  cameraOverlay: {
    flex: 1,
    justifyContent: 'space-between',
    padding: 14,
  },

  detectingBanner: {
    flexDirection: 'row',
    alignItems: 'center',
    alignSelf: 'flex-end',
    backgroundColor: 'rgba(0, 0, 0, 0.5)',
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 16,
    gap: 8,
  },
  detectingPulse: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: '#34D399',
  },
  detectingText: {
    color: '#FFFFFF',
    fontSize: 12,
    fontWeight: '600',
  },

  handGuide: {
    alignItems: 'center',
    justifyContent: 'center',
  },
  handGuideFrame: {
    width: 180,
    height: 140,
    borderWidth: 2,
    borderColor: 'rgba(255, 255, 255, 0.35)',
    borderRadius: 20,
    borderStyle: 'dashed',
  },
  handGuideText: {
    color: 'rgba(255, 255, 255, 0.6)',
    fontSize: 12,
    marginTop: 8,
    fontWeight: '500',
  },

  cameraControls: {
    flexDirection: 'row',
    justifyContent: 'space-around',
    alignItems: 'center',
  },
  cameraBtn: {
    width: 42,
    height: 42,
    borderRadius: 21,
    backgroundColor: 'rgba(255, 255, 255, 0.2)',
    justifyContent: 'center',
    alignItems: 'center',
  },
  cameraBtnPressed: { backgroundColor: 'rgba(255, 255, 255, 0.35)' },
  cameraBtnText: { fontSize: 18 },
  cameraBtnPlaceholder: { width: 42, height: 42 },

  detectBtn: {
    width: 64,
    height: 64,
    borderRadius: 32,
    borderWidth: 4,
    borderColor: '#FFFFFF',
    justifyContent: 'center',
    alignItems: 'center',
  },
  detectBtnActive: { borderColor: '#34D399' },
  detectBtnPressed: { opacity: 0.8 },
  detectBtnInner: {
    width: 48,
    height: 48,
    borderRadius: 24,
    backgroundColor: '#FFFFFF',
  },
  detectBtnInnerActive: {
    width: 28,
    height: 28,
    borderRadius: 4,
    backgroundColor: '#34D399',
  },

  // Transcript
  transcriptSection: {
    flex: 1,
    backgroundColor: '#F8FAFC',
  },
  transcriptHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 20,
    paddingTop: 16,
    paddingBottom: 10,
  },
  transcriptTitle: { fontSize: 16, fontWeight: '700', color: '#0F172A' },
  transcriptCount: { fontSize: 12, fontWeight: '500', color: '#94A3B8' },

  transcriptScroll: { flex: 1 },
  transcriptList: {
    paddingHorizontal: 20,
    paddingBottom: 8,
  },

  detectedItem: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    backgroundColor: '#FFFFFF',
    borderRadius: 12,
    padding: 14,
    marginBottom: 8,
    borderWidth: 1,
    borderColor: '#F1F5F9',
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 1 },
    shadowOpacity: 0.04,
    shadowRadius: 3,
    elevation: 1,
    gap: 12,
  },
  detectedItemLatest: {
    borderColor: '#A7F3D0',
    backgroundColor: '#F0FDF9',
  },
  detectedDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: '#059669',
    marginTop: 6,
  },
  detectedContent: {
    flex: 1,
  },
  detectedText: {
    fontSize: 15,
    lineHeight: 22,
    color: '#1E293B',
    fontWeight: '400',
  },
  detectedTime: {
    fontSize: 11,
    color: '#94A3B8',
    fontWeight: '500',
    marginTop: 4,
  },
  detectedItemHighContrast: {
    backgroundColor: '#1A1A1A',
    borderColor: '#333333',
  },
  partialSentence: {
    borderColor: '#93C5FD',
    backgroundColor: '#EFF6FF',
    borderStyle: 'dashed',
  },
  partialDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: '#3B82F6',
    marginTop: 6,
  },
  partialText: {
    fontStyle: 'italic',
    color: '#3B82F6',
  },
  highContrastText: {
    color: '#FFFFFF',
  },
  highContrastMuted: {
    color: '#AAAAAA',
  },

  emptyState: {
    alignItems: 'center',
    paddingVertical: 32,
  },
  emptyIcon: {
    fontSize: 36,
    marginBottom: 12,
  },
  emptyText: {
    fontSize: 14,
    color: '#94A3B8',
    textAlign: 'center',
    lineHeight: 20,
    paddingHorizontal: 24,
  },

  // Action bar
  actionBar: {
    flexDirection: 'row',
    paddingHorizontal: 20,
    paddingVertical: 14,
    gap: 12,
    backgroundColor: '#FFFFFF',
    borderTopWidth: 1,
    borderTopColor: '#E2E8F0',
  },
  speakBtn: {
    flex: 2,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: '#059669',
    paddingVertical: 14,
    borderRadius: 12,
    gap: 8,
  },
  speakBtnActive: { backgroundColor: '#DC2626' },
  speakBtnPressed: { opacity: 0.9 },
  speakBtnIcon: { fontSize: 18 },
  speakBtnText: { fontSize: 15, fontWeight: '700', color: '#FFFFFF' },
  speakBtnTextActive: { color: '#FFFFFF' },

  clearBtn: {
    flex: 1,
    paddingVertical: 14,
    borderRadius: 12,
    backgroundColor: '#F1F5F9',
    justifyContent: 'center',
    alignItems: 'center',
  },
  clearBtnPressed: { backgroundColor: '#E2E8F0' },
  clearBtnText: { fontSize: 15, fontWeight: '600', color: '#64748B' },

  settingsBtn: {
    width: 48,
    paddingVertical: 14,
    borderRadius: 12,
    backgroundColor: '#64748B',
    justifyContent: 'center',
    alignItems: 'center',
  },
  settingsBtnPressed: { backgroundColor: '#475569' },
  settingsBtnIcon: { fontSize: 20, color: '#FFFFFF' },

  // Permission
  permissionContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    backgroundColor: '#F8FAFC',
    padding: 24,
  },
  permissionCard: {
    backgroundColor: '#FFFFFF',
    borderRadius: 20,
    padding: 32,
    alignItems: 'center',
    width: '100%',
    maxWidth: 340,
    borderWidth: 1,
    borderColor: '#E2E8F0',
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.08,
    shadowRadius: 12,
    elevation: 4,
  },
  permissionIcon: { fontSize: 48, marginBottom: 16 },
  permissionTitle: { fontSize: 20, fontWeight: '700', color: '#0F172A', marginBottom: 8 },
  permissionText: { fontSize: 15, color: '#64748B', fontWeight: '500' },
  permissionDescription: {
    fontSize: 14,
    color: '#64748B',
    textAlign: 'center',
    lineHeight: 21,
    marginBottom: 24,
  },
  permissionButton: {
    backgroundColor: '#059669',
    paddingVertical: 14,
    paddingHorizontal: 32,
    borderRadius: 12,
  },
  permissionButtonPressed: { opacity: 0.9 },
  permissionButtonText: { color: '#FFFFFF', fontSize: 16, fontWeight: '700' },

  // Settings Modal
  settingsModal: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    backgroundColor: 'rgba(0, 0, 0, 0.5)',
    justifyContent: 'center',
    alignItems: 'center',
    padding: 20,
    zIndex: 100,
  },
  settingsBackdrop: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
  },
  settingsContent: {
    backgroundColor: '#FFFFFF',
    borderRadius: 20,
    width: '100%',
    maxWidth: 500,
    maxHeight: '80%',
    overflow: 'hidden',
  },
  settingsHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 24,
    paddingVertical: 20,
    borderBottomWidth: 1,
    borderBottomColor: '#E2E8F0',
  },
  settingsTitle: {
    fontSize: 24,
    fontWeight: '700',
    color: '#1E293B',
  },
  settingsCloseBtn: {
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: '#F1F5F9',
    justifyContent: 'center',
    alignItems: 'center',
  },
  settingsCloseBtnText: {
    fontSize: 20,
    color: '#64748B',
    fontWeight: '600',
  },
  settingsScroll: {
    padding: 24,
  },
});
