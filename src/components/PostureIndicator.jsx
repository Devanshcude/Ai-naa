export default function PostureIndicator({ status, score, neckAngle }) {
  const statusClass =
    status === 'ALIGNED'   ? 'good'    :
    status === 'FAIR'      ? 'fair'    :
    status === 'SLOUCHING' ? 'bad'     :
    status === 'NO_PERSON' ? 'absent'  : 'absent'

  const dotClass =
    status === 'SLOUCHING' ? 'bad'    :
    status === 'FAIR'      ? 'fair'   :
    status === 'NO_PERSON' ? 'absent' :
    status === 'WAITING'   ? 'absent' : 'good'

  const label =
    status === 'NO_PERSON' ? 'No person' :
    status === 'WAITING'   ? 'Initialising…' : status

  return (
    <div className="glass-card posture-indicator" id="posture-indicator">
      <div className={`posture-dot ${dotClass}`} />
      <div>
        <div className="posture-label">Posture</div>
        <div className={`posture-value ${statusClass}`}>{label}</div>
        <div style={{ fontSize: '0.7rem', color: 'rgba(255,255,255,0.4)', marginTop: '2px', fontFamily: 'var(--font-display)' }}>
          {status === 'NO_PERSON' || status === 'WAITING'
            ? 'Stand in frame'
            : `${score}/100 · Neck ${neckAngle}°`}
        </div>
      </div>
    </div>
  )
}
