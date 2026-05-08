export default function ConfidenceScore({ score, status }) {
  const gradient =
    status === 'SLOUCHING' ? 'linear-gradient(135deg, #ff1744, #ff6d00)' :
    status === 'FAIR'      ? 'linear-gradient(135deg, #ffab00, #ff6d00)' :
    status === 'NO_PERSON' || status === 'WAITING'
                           ? 'linear-gradient(135deg, rgba(255,255,255,0.2), rgba(255,255,255,0.1))' :
                             'linear-gradient(135deg, #00e5ff, #d500f9)'

  return (
    <div className="glass-card confidence-score" id="confidence-score">
      <div className="confidence-label">Confidence</div>
      <div className="confidence-value" style={{ backgroundImage: gradient, color: 'transparent', WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent', backgroundClip: 'text' }}>
        {score}
      </div>
      <div className="confidence-unit">/ 100</div>
    </div>
  )
}
