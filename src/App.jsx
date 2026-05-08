import { useState, useEffect, useRef, useCallback } from 'react'
import './index.css'

import ClockWidget from './components/ClockWidget'
import PostureIndicator from './components/PostureIndicator'
import VoiceStatus from './components/VoiceStatus'
import ConfidenceScore from './components/ConfidenceScore'
import AinaaBrand from './components/AinaaBrand'
import AnalysisPanel from './components/AnalysisPanel'
import HairstylePanel from './components/HairstylePanel'

const BACKEND_URL = 'http://localhost:8000'
const WS_URL = 'ws://localhost:8000/ws/metrics'

// ────────────────────────────────────────────────
// Posture math (mirrors backend logic in JS)
// ────────────────────────────────────────────────
function calcAngle(a, b, c) {
  const ba = [a[0] - b[0], a[1] - b[1]]
  const bc = [c[0] - b[0], c[1] - b[1]]
  const dot = ba[0] * bc[0] + ba[1] * bc[1]
  const magA = Math.sqrt(ba[0] ** 2 + ba[1] ** 2)
  const magB = Math.sqrt(bc[0] ** 2 + bc[1] ** 2)
  const cos = Math.max(-1, Math.min(1, dot / (magA * magB + 1e-8)))
  return (Math.acos(cos) * 180) / Math.PI
}

function analyzePosture(landmarks) {
  // landmark indices
  const NOSE = 0, L_EAR = 7, R_EAR = 8
  const L_SH = 11, R_SH = 12, L_HIP = 23, R_HIP = 24

  const pt = (i) => [landmarks[i].x, landmarks[i].y]

  const nose = pt(NOSE)
  const lEar = pt(L_EAR), rEar = pt(R_EAR)
  const lSh = pt(L_SH), rSh = pt(R_SH)

  const midEar = [(lEar[0] + rEar[0]) / 2, (lEar[1] + rEar[1]) / 2]
  const midSh = [(lSh[0] + rSh[0]) / 2, (lSh[1] + rSh[1]) / 2]

  // Neck inclination
  const vertPt = [midSh[0], midSh[1] - 0.3]
  const neckAngle = calcAngle(midEar, midSh, vertPt)
  const neckScore = Math.max(0, 100 - neckAngle * 3)

  // Shoulder tilt
  const shDy = Math.abs(lSh[1] - rSh[1])
  const shTilt = (Math.atan2(shDy, Math.abs(lSh[0] - rSh[0]) + 1e-8) * 180) / Math.PI
  const shScore = Math.max(0, 100 - shTilt * 4)

  const hipVis = Math.min(landmarks[L_HIP]?.visibility ?? 0, landmarks[R_HIP]?.visibility ?? 0)
  
  let torsoAngle = 0
  let torsoScore = 100
  let composite = 0

  if (hipVis > 0.3) {
    const lHip = pt(L_HIP), rHip = pt(R_HIP)
    const midHip = [(lHip[0] + rHip[0]) / 2, (lHip[1] + rHip[1]) / 2]
    // Torso lean
    torsoAngle = calcAngle([midHip[0], midHip[1] - 0.3], midHip, midSh)
    torsoScore = Math.max(0, 100 - torsoAngle * 2.5)
    
    composite = Math.max(0, Math.min(100,
      neckScore * 0.45 + shScore * 0.25 + torsoScore * 0.30
    ))
  } else {
    // Hips not visible (e.g. face & chest only)
    composite = Math.max(0, Math.min(100,
      neckScore * 0.65 + shScore * 0.35
    ))
  }

  const status = composite >= 75 ? 'ALIGNED' : composite >= 50 ? 'FAIR' : 'SLOUCHING'

  return {
    status,
    composite_score: Math.round(composite * 10) / 10,
    neck_angle: Math.round(neckAngle * 10) / 10,
    shoulder_tilt: Math.round(shTilt * 10) / 10,
    torso_angle: Math.round(torsoAngle * 10) / 10,
    has_person: true,
    gesture: 'None',
  }
}

// ────────────────────────────────────────────────
// Landmark visibility check
// ────────────────────────────────────────────────
function landmarksVisible(lms) {
  // Removed hips (23, 24) to track even when only face and chest are visible
  const needed = [0, 7, 8, 11, 12]
  return needed.every(i => lms[i] && (lms[i].visibility ?? 1) > 0.3)
}

export default function App() {
  const [postureData, setPostureData] = useState({
    status: 'WAITING', composite_score: 0, neck_angle: 0,
    shoulder_tilt: 0, torso_angle: 0, has_person: false, gesture: 'None'
  })
  const [poseReady, setPoseReady] = useState(false)
  const [cameraError, setCameraError] = useState(null)

  const [voiceEnabled, setVoiceEnabled] = useState(false)
  const [isListening, setIsListening] = useState(false)
  const [isProcessing, setIsProcessing] = useState(false)
  const [transcript, setTranscript] = useState('')
  const [analysisData, setAnalysisData] = useState(null)
  const [showTranscript, setShowTranscript] = useState(false)
  const [aiResponse, setAiResponse] = useState('')
  const [showAiResponse, setShowAiResponse] = useState(false)
  const [greeting, setGreeting] = useState(true)
  const [hairstyleData, setHairstyleData] = useState(null)
  const [isLoadingHairstyle, setIsLoadingHairstyle] = useState(false)
  const [isLoadingOutfit, setIsLoadingOutfit] = useState(false)
  const [backendOnline, setBackendOnline] = useState(false)

  const recognitionRef = useRef(null)
  const wsRef = useRef(null)
  const transcriptTimerRef = useRef(null)
  const aiResponseTimerRef = useRef(null)
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const wakeActiveRef = useRef(false)
  const commandTimerRef = useRef(null)
  const isProcessingRef = useRef(false)
  const postureHistoryRef = useRef([])
  const poseLandmarkerRef = useRef(null)
  const animFrameRef = useRef(null)
  const streamRef = useRef(null)

  // Hide greeting after 3.5 s
  useEffect(() => {
    const t = setTimeout(() => setGreeting(false), 3500)
    return () => clearTimeout(t)
  }, [])

  // ── Check backend health ──────────────────────
  useEffect(() => {
    const check = async () => {
      try {
        const r = await fetch(`${BACKEND_URL}/health`)
        if (r.ok) setBackendOnline(true)
      } catch { setBackendOnline(false) }
    }
    check()
    const id = setInterval(check, 10000)
    return () => clearInterval(id)
  }, [])

  // ── WebSocket (backend posture — used only when pose landmarker fails) ──
  useEffect(() => {
    let ws, reconnectTimer
    const connect = () => {
      try {
        ws = new WebSocket(WS_URL)
        ws.onopen = () => console.log('[Ainaa] WS connected')
        ws.onclose = () => { reconnectTimer = setTimeout(connect, 5000) }
        ws.onerror = () => ws.close()
        wsRef.current = ws
      } catch {}
    }
    connect()
    return () => { clearTimeout(reconnectTimer); wsRef.current?.close() }
  }, [])

  // ── Browser camera + MediaPipe PoseLandmarker ──
  useEffect(() => {
    let cancelled = false

    async function init() {
      // 1. Request camera
      let stream
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }
        })
      } catch (err) {
        setCameraError('Camera permission denied. Please allow camera access and refresh.')
        return
      }
      if (cancelled) { stream.getTracks().forEach(t => t.stop()); return }
      streamRef.current = stream

      const video = videoRef.current
      if (!video) return
      video.srcObject = stream
      await new Promise(res => { video.onloadedmetadata = res })
      await video.play()

      // 2. Load MediaPipe PoseLandmarker
      try {
        const { PoseLandmarker, FilesetResolver } = await import('@mediapipe/tasks-vision')
        const vision = await FilesetResolver.forVisionTasks(
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
        )
        const landmarker = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task',
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numPoses: 1,
          minPoseDetectionConfidence: 0.5,
          minPosePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        })
        if (cancelled) { landmarker.close(); return }
        poseLandmarkerRef.current = landmarker
        setPoseReady(true)

        // 3. Detection loop
        const canvas = canvasRef.current
        const ctx = canvas?.getContext('2d')

        let lastTime = -1
        function detect(timestamp) {
          if (cancelled) return
          animFrameRef.current = requestAnimationFrame(detect)

          if (!video.readyState || video.readyState < 2) return
          if (timestamp === lastTime) return
          lastTime = timestamp

          // Sync canvas size
          if (canvas) {
            canvas.width = video.videoWidth
            canvas.height = video.videoHeight
          }

          const results = poseLandmarkerRef.current?.detectForVideo(video, timestamp)

          if (ctx && canvas) {
            // Mirror canvas (already done by CSS transform on video, canvas mirrors too)
            ctx.clearRect(0, 0, canvas.width, canvas.height)
          }

          if (results?.landmarks?.length > 0) {
            const lms = results.landmarks[0]
            if (landmarksVisible(lms)) {
              const p = analyzePosture(lms)
              postureHistoryRef.current.push(p.composite_score)
              if (postureHistoryRef.current.length > 8)
                postureHistoryRef.current = postureHistoryRef.current.slice(-8)
              const hist = postureHistoryRef.current
              const smooth = Math.round((hist.reduce((a, b) => a + b, 0) / hist.length) * 10) / 10

              // Draw skeleton on canvas
              if (ctx && canvas) {
                drawSkeleton(ctx, lms, canvas.width, canvas.height, p.status)
              }

              setPostureData({ ...p, composite_score: smooth })
            }
          } else {
            postureHistoryRef.current = []
            setPostureData(prev => ({
              ...prev, status: 'NO_PERSON', composite_score: 0,
              neck_angle: 0, shoulder_tilt: 0, has_person: false
            }))
          }
        }
        animFrameRef.current = requestAnimationFrame(detect)

      } catch (err) {
        console.error('[Ainaa] PoseLandmarker init failed:', err)
        // Graceful fallback — camera still shows, posture from backend WS
        setPoseReady(false)
      }
    }

    init()

    return () => {
      cancelled = true
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current)
      if (poseLandmarkerRef.current) { poseLandmarkerRef.current.close(); poseLandmarkerRef.current = null }
      if (streamRef.current) streamRef.current.getTracks().forEach(t => t.stop())
    }
  }, [])

  // ── Draw skeleton on overlay canvas ──────────
  function drawSkeleton(ctx, landmarks, w, h, status) {
    const CONNECTIONS = [
      [0,7],[0,8],[7,11],[8,12],[11,12],
      [11,13],[13,15],[12,14],[14,16],
      [11,23],[12,24],[23,24],
      [23,25],[24,26],[25,27],[26,28]
    ]
    const color = status === 'ALIGNED' ? '#00e676' : status === 'FAIR' ? '#ffab00' : '#ff1744'

    ctx.strokeStyle = color
    ctx.lineWidth = 2
    ctx.shadowColor = color
    ctx.shadowBlur = 8

    for (const [s, e] of CONNECTIONS) {
      const sl = landmarks[s], el = landmarks[e]
      if (!sl || !el) continue
      if ((sl.visibility ?? 1) < 0.3 || (el.visibility ?? 1) < 0.3) continue
      ctx.beginPath()
      ctx.moveTo(sl.x * w, sl.y * h)
      ctx.lineTo(el.x * w, el.y * h)
      ctx.stroke()
    }

    // Dots
    ctx.shadowBlur = 0
    for (const lm of landmarks) {
      if ((lm.visibility ?? 1) < 0.3) continue
      ctx.beginPath()
      ctx.arc(lm.x * w, lm.y * h, 4, 0, Math.PI * 2)
      ctx.fillStyle = color
      ctx.fill()
    }
  }

  // ── Capture current video frame as JPEG blob ──
  const captureFrame = useCallback(() => {
    const video = videoRef.current
    if (!video || !video.videoWidth) return null
    const offscreen = document.createElement('canvas')
    offscreen.width = video.videoWidth
    offscreen.height = video.videoHeight
    offscreen.getContext('2d').drawImage(video, 0, 0)
    return new Promise(res => offscreen.toBlob(res, 'image/jpeg', 0.85))
  }, [])

  // ── TTS ──────────────────────────────────────
  const speak = useCallback((text) => {
    if (!window.speechSynthesis) return
    window.speechSynthesis.cancel()
    const u = new SpeechSynthesisUtterance(text)
    u.rate = 0.95; u.pitch = 1.0; u.volume = 1.0
    const voices = window.speechSynthesis.getVoices()
    const pref = voices.find(v => v.lang.startsWith('en') && (v.name.includes('Google') || v.name.includes('Female')))
    if (pref) u.voice = pref
    window.speechSynthesis.speak(u)
  }, [])

  const showResponseToast = useCallback((text) => {
    setAiResponse(text)
    setShowAiResponse(true)
    clearTimeout(aiResponseTimerRef.current)
    aiResponseTimerRef.current = setTimeout(() => setShowAiResponse(false), 8000)
  }, [])

  // ── Hairstyle Analysis ────────────────────────
  const fetchHairstyle = useCallback(async () => {
    if (isLoadingHairstyle) return
    setIsLoadingHairstyle(true)
    speak('Analyzing your face shape and style…')
    showResponseToast('🔍 Detecting face shape…')
    try {
      const blob = await captureFrame()
      let res
      if (blob && backendOnline) {
        // Send the live browser frame to the backend for FaceMesh analysis
        const form = new FormData()
        form.append('file', blob, 'frame.jpg')
        res = await fetch(`${BACKEND_URL}/api/v1/analyze/hairstyle`, { method: 'POST', body: form })
      } else if (backendOnline) {
        // No frame captured yet — let backend use its own camera buffer
        res = await fetch(`${BACKEND_URL}/api/v1/analyze/hairstyle`, { method: 'POST' })
      } else {
        throw new Error('Backend offline')
      }
      const data = await res.json()
      if (data.error && !data.face_shape) throw new Error(data.error)
      setHairstyleData(data)
      speak(`I detected a ${data.face_shape} face shape. Check out your personalized hairstyle and sunglasses recommendations!`)
      showResponseToast(`✂️ ${data.face_shape} face — ${data.hairstyle_recommendations?.[0]?.name} suits you best!`)
    } catch (err) {
      console.error('[Ainaa] Hairstyle error:', err)
      speak('Hairstyle analysis is unavailable. Make sure the backend is running.')
      showResponseToast('⚠️ Backend offline — start the Python server.')
    } finally {
      setIsLoadingHairstyle(false)
    }
  }, [isLoadingHairstyle, speak, showResponseToast, captureFrame, backendOnline])

  // Keyboard shortcut: H
  useEffect(() => {
    const handleKey = (e) => {
      if ((e.key === 'h' || e.key === 'H') && !hairstyleData && !isLoadingHairstyle)
        fetchHairstyle()
    }
    window.addEventListener('keydown', handleKey)
    return () => window.removeEventListener('keydown', handleKey)
  }, [fetchHairstyle, hairstyleData, isLoadingHairstyle])

  // ── Outfit Analysis ───────────────────────────
  const analyzeOutfit = useCallback(async () => {
    if (isLoadingOutfit) return
    if (!backendOnline) {
      speak('Backend is offline. Please start the Python server.')
      showResponseToast('⚠️ Backend offline — start the Python server.')
      return
    }
    setIsLoadingOutfit(true)
    speak('Analyzing your style and outfit.')
    showResponseToast('✨ AI Stylist analyzing your look...')
    try {
      // Capture current browser frame and send to backend
      const blob = await captureFrame()
      let res
      if (blob) {
        const form = new FormData()
        form.append('file', blob, 'frame.jpg')
        res = await fetch(`${BACKEND_URL}/api/v1/analyze/outfit`, { method: 'POST', body: form })
      } else {
        res = await fetch(`${BACKEND_URL}/api/v1/analyze/outfit`, { method: 'POST' })
      }
      const data = await res.json()
      setAnalysisData(data)
      speak(`I rate this look ${data.rating} out of 10. ${data.analysis} ${data.suggestions || ''}`)
      showResponseToast(`⭐ ${data.rating}/10 — ${data.analysis}`)
    } catch (err) {
      console.error('[Ainaa] Stylist error:', err)
      showResponseToast('⚠️ Error connecting to AI Stylist.')
    } finally {
      setIsLoadingOutfit(false)
    }
  }, [backendOnline, speak, showResponseToast, captureFrame, isLoadingOutfit])

  // ── Command Handler ───────────────────────────
  const handleCommand = useCallback(async (command) => {
    const cmd = command.toLowerCase().trim()
    if (cmd.length < 2 || isProcessingRef.current) return
    isProcessingRef.current = true
    setIsProcessing(true)

    try {
      if (cmd.match(/hairstyle|haircut|hair style|suggest hair|face shape|what.*hair|hair.*suit/)) {
        await fetchHairstyle()
      } else if (cmd.match(/rate|outfit|fit|style|wear|look|dress|cloth/)) {
        await analyzeOutfit()
      } else if (cmd.match(/posture|standing|slouch|back|straight|spine|sit/)) {
        const s = postureData
        if (s.status === 'SLOUCHING')
          speak(`Posture score is ${Math.round(s.composite_score)}. You're slouching. Pull your shoulders back and lift your chin.`)
        else if (s.status === 'FAIR')
          speak(`Posture is fair at ${Math.round(s.composite_score)}. A small adjustment would help.`)
        else if (s.status === 'NO_PERSON')
          speak('I can\'t see you. Please stand in front of the camera.')
        else
          speak(`Posture is great. Score ${Math.round(s.composite_score)} out of 100.`)
        showResponseToast(`📊 Posture: ${Math.round(s.composite_score)}/100 — ${s.status}`)
      } else if (cmd.match(/score|confidence|number/)) {
        speak(`Your confidence score is ${Math.round(postureData.composite_score)} out of 100.`)
      } else if (cmd.match(/time|clock/)) {
        const n = new Date(); const h = n.getHours() % 12 || 12; const m = n.getMinutes()
        speak(`It's ${h}:${m.toString().padStart(2, '0')} ${n.getHours() >= 12 ? 'PM' : 'AM'}.`)
      } else if (cmd.match(/hello|hi|hey|greet|how are/)) {
        speak("Hello! I'm Ainaa, your smart mirror. Ask me to rate your outfit or check your posture.")
      } else {
        if (backendOnline) {
          try {
            const res = await fetch(`${BACKEND_URL}/api/v1/chat`, {
              method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ message: cmd })
            })
            const data = await res.json()
            speak(data.response)
            showResponseToast(data.response)
          } catch {
            speak("Sorry, I didn't catch that. Try: rate my outfit, or check my posture.")
          }
        } else {
          speak("Sorry, I didn't catch that. Try: rate my outfit, or check my posture.")
        }
      }
    } catch (err) {
      console.error('[Ainaa] Command error:', err)
      speak('Something went wrong. Please try again.')
    } finally {
      isProcessingRef.current = false
      setIsProcessing(false)
      wakeActiveRef.current = false
      setIsListening(false)
    }
  }, [speak, showResponseToast, postureData, fetchHairstyle, analyzeOutfit, backendOnline])

  // ── Voice Recognition ─────────────────────────
  const startVoice = useCallback(() => {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition
    if (!SR) { console.warn('[Ainaa] No SpeechRecognition'); return }
    if (recognitionRef.current) {
      recognitionRef.current.onend = null
      recognitionRef.current.abort()
    }
    const rec = new SR()
    rec.continuous = true
    rec.interimResults = true
    rec.lang = 'en-US'
    rec.maxAlternatives = 3

    rec.onresult = (event) => {
      let finalText = '', interimText = ''
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const t = event.results[i][0].transcript
        if (event.results[i].isFinal) finalText += t
        else interimText += t
      }
      const display = finalText || interimText
      if (display) {
        setTranscript(display)
        setShowTranscript(true)
        clearTimeout(transcriptTimerRef.current)
        transcriptTimerRef.current = setTimeout(() => setShowTranscript(false), 4000)
      }
      const combined = (finalText + ' ' + interimText).toLowerCase()
      if (!wakeActiveRef.current && !isProcessingRef.current) {
        if (combined.includes('hey') || combined.includes('ainaa') || combined.includes('aina') || combined.includes('mirror')) {
          wakeActiveRef.current = true
          setIsListening(true)
          speak("I'm listening.")
          return
        }
      }
      if (wakeActiveRef.current && finalText && !isProcessingRef.current) {
        let cmd = finalText.toLowerCase().replace(/\b(hey|ainaa|aina|ayna|anna|mirror)\b/g, '').trim()
        if (cmd.length > 2) {
          clearTimeout(commandTimerRef.current)
          commandTimerRef.current = setTimeout(() => handleCommand(cmd), 800)
        }
      }
    }
    rec.onerror = (e) => {
      if (e.error !== 'no-speech' && e.error !== 'aborted')
        console.error('[Ainaa] Speech error:', e.error)
    }
    rec.onend = () => { setTimeout(() => { try { rec.start() } catch {} }, 200) }
    try { rec.start() } catch (e) { console.error('[Ainaa] Could not start recognition:', e) }
    recognitionRef.current = rec
    setVoiceEnabled(true)
  }, [speak, handleCommand])

  useEffect(() => {
    return () => {
      if (recognitionRef.current) {
        recognitionRef.current.onend = null
        recognitionRef.current.abort()
      }
    }
  }, [])

  const score = Math.round(postureData.composite_score || 0)

  return (
    <div className="mirror-container" id="ainaa-mirror">

      {/* Greeting overlay */}
      {greeting && (
        <div className="greeting-overlay">
          <div className="greeting-logo">AINAA</div>
          <div className="greeting-tagline">Reflecting the best version of you</div>
        </div>
      )}

      {/* Camera error state */}
      {cameraError && (
        <div className="camera-error-overlay">
          <div className="camera-error-icon">📷</div>
          <div className="camera-error-msg">{cameraError}</div>
        </div>
      )}

      {/* Live video feed (browser camera) — mirrored by CSS */}
      <video
        ref={videoRef}
        className="mirror-feed"
        autoPlay
        playsInline
        muted
        id="mirror-video"
      />

      {/* Skeleton overlay canvas */}
      <canvas
        ref={canvasRef}
        className="skeleton-canvas"
        id="skeleton-canvas"
      />

      {/* Backend status badge */}
      <div className={`backend-badge ${backendOnline ? 'online' : 'offline'}`}>
        <span className="backend-dot" />
        <span>{backendOnline ? 'AI Online' : 'AI Offline'}</span>
      </div>

      {/* PoseLandmarker loading indicator */}
      {!poseReady && !cameraError && (
        <div className="pose-loading-badge">
          <span className="pose-spinner" />
          <span>Loading pose model…</span>
        </div>
      )}

      {/* HUD Overlay */}
      <div className="hud-overlay">
        <div className="hud-top">
          <ClockWidget />
          <PostureIndicator
            status={postureData.status}
            score={score}
            neckAngle={postureData.neck_angle}
          />
        </div>
        <div className="hud-bottom">
          <ConfidenceScore score={score} status={postureData.status} />
          <button
            className={`glass-card hair-style-btn ${isLoadingOutfit ? 'loading' : ''}`}
            id="outfit-btn"
            onClick={analyzeOutfit}
            disabled={isLoadingOutfit}
            title="Ask Voice 'Rate my outfit' or click to get complete AI Style Analysis"
          >
            {isLoadingOutfit ? (
              <span className="hair-btn-spinner" />
            ) : (
              <span className="hair-btn-icon">✨</span>
            )}
            <span className="hair-btn-label">{isLoadingOutfit ? 'Analyzing…' : 'AI Stylist'}</span>
          </button>
          <VoiceStatus
            isListening={isListening}
            isProcessing={isProcessing}
            voiceEnabled={voiceEnabled}
            onActivate={startVoice}
          />
          <AinaaBrand />
        </div>
      </div>

      {/* Transcript toast */}
      {showTranscript && transcript && (
        <div className="transcript-toast">
          <span className="highlight">🎤 </span>{transcript}
        </div>
      )}

      {/* AI Response toast */}
      {showAiResponse && aiResponse && (
        <div className="ai-response-toast">
          <span className="highlight">🤖 </span>{aiResponse}
        </div>
      )}

      {/* Panels */}
      <AnalysisPanel data={analysisData} onClose={() => setAnalysisData(null)} />
      <HairstylePanel
        data={hairstyleData}
        onClose={() => setHairstyleData(null)}
        onAnalyzeOutfit={() => handleCommand('rate my outfit')}
      />
    </div>
  )
}
