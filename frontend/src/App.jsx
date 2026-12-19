import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  Car,
  CheckCircle2,
  Cpu,
  Eye,
  Search,
  Upload,
  Wrench,
} from 'lucide-react';

const CATEGORIES = ['ALL', 'maintenance', 'braking', 'lighting', 'body_exterior', 'suspension'];

export default function App() {
  const [health, setHealth] = useState(null);
  const [taxonomy, setTaxonomy] = useState(null);
  const [samples, setSamples] = useState([]);

  const [file, setFile] = useState(null);
  const [selectedSample, setSelectedSample] = useState('');
  const [camHead, setCamHead] = useState('model_family');
  const [energyThresh, setEnergyThresh] = useState(-2.0);
  const [category, setCategory] = useState('ALL');

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);

  // Mechanic one-tap confirmed attributes for catalog filtering
  const [confirmed, setConfirmed] = useState({
    model_family: '',
    generation: '',
    body_type: '',
    color: '',
  });
  const [catalog, setCatalog] = useState(null);
  const [showJson, setShowJson] = useState(false);

  useEffect(() => {
    fetch('/api/health').then((r) => r.json()).then(setHealth).catch(() => {});
    fetch('/api/taxonomy').then((r) => r.json()).then(setTaxonomy).catch(() => {});
    fetch('/api/samples')
      .then((r) => r.json())
      .then((d) => setSamples(d.samples || []))
      .catch(() => {});
  }, []);

  async function runInference(overrideSample) {
    const sampleToUse = overrideSample !== undefined ? overrideSample : selectedSample;
    if (!file && !sampleToUse) {
      setError('Upload a vehicle photo or choose a sample VW image first.');
      return;
    }

    setLoading(true);
    setError('');
    try {
      const form = new FormData();
      if (file) {
        form.append('file', file);
      } else {
        form.append('sample_path', sampleToUse);
      }
      form.append('cam_head', camHead);
      form.append('energy_threshold', String(energyThresh));
      form.append('category', category);

      const res = await fetch('/api/predict', { method: 'POST', body: form });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Request failed (${res.status})`);
      }
      const data = await res.json();
      setResult(data);
      const top1 = data.stage2.top1;
      setConfirmed({
        model_family: top1.model_family,
        generation: top1.generation,
        body_type: top1.body_type,
        color: top1.color,
      });
      setCatalog(data.stage3.catalog);
    } catch (err) {
      setError(err.message || 'Prediction failed');
    } finally {
      setLoading(false);
    }
  }

  async function refreshParts(nextConfirmed, nextCategory = category) {
    if (!nextConfirmed.model_family || !nextConfirmed.generation) return;
    const params = new URLSearchParams({
      model_family: nextConfirmed.model_family,
      generation: nextConfirmed.generation,
      body_type: nextConfirmed.body_type,
      color: nextConfirmed.color,
      category: nextCategory,
      limit: '25',
    });
    const res = await fetch(`/api/parts?${params.toString()}`);
    if (res.ok) {
      setCatalog(await res.json());
    }
  }

  function handleConfirmChange(field, value) {
    const next = { ...confirmed, [field]: value };
    if (
      field === 'model_family' &&
      taxonomy?.valid_gens_for_model?.[value]?.length &&
      !taxonomy.valid_gens_for_model[value].includes(next.generation)
    ) {
      next.generation = taxonomy.valid_gens_for_model[value][0];
    }
    setConfirmed(next);
    refreshParts(next);
  }

  function formatLabel(head, key) {
    if (head === 'generation' && taxonomy?.generation_labels?.[key]) {
      return taxonomy.generation_labels[key];
    }
    return key.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>AutoPart-Vision</h1>
          <p>
            Two-Stage YOLOv8 + EfficientNet-B2 Multi-Task Vehicle Recognition &amp; OEM Spare-Part Lookup
          </p>
        </div>
        <div className="status-pill">
          <span className="status-dot" />
          <Cpu size={15} />
          <span>
            {health
              ? `${health.device.toUpperCase()} · ${health.checkpoint}`
              : 'Connecting to FastAPI backend...'}
          </span>
        </div>
      </header>

      <section className="controls-card">
        <div className="field">
          <label>1. Upload Vehicle Photo (.jpg, .png, .webp)</label>
          <label className="upload-box">
            <Upload size={16} />
            <span style={{ fontSize: '0.88rem', overflow: 'hidden', textOverflow: 'ellipsis' }}>
              {file ? file.name : 'Choose a car photo...'}
            </span>
            <input
              type="file"
              accept=".jpg,.jpeg,.png,.webp"
              style={{ display: 'none' }}
              onChange={(e) => {
                const f = e.target.files?.[0] || null;
                setFile(f);
                if (f) setSelectedSample('');
              }}
            />
          </label>
        </div>

        <div className="field">
          <label>Or Pick Sample VW Photo</label>
          <select
            value={selectedSample}
            onChange={(e) => {
              setSelectedSample(e.target.value);
              setFile(null);
            }}
          >
            <option value="">Select sample...</option>
            {samples.map((s) => (
              <option key={s.id} value={s.id}>
                {s.label}
              </option>
            ))}
          </select>
        </div>

        <div style={{ display: 'flex', gap: '10px', alignItems: 'end' }}>
          <div className="field" style={{ flex: 1 }}>
            <label>Grad-CAM++ Head</label>
            <select value={camHead} onChange={(e) => setCamHead(e.target.value)}>
              {taxonomy &&
                Object.entries(taxonomy.head_display_names).map(([k, label]) => (
                  <option key={k} value={k}>
                    {label}
                  </option>
                ))}
            </select>
          </div>
          <button className="btn" onClick={() => runInference()} disabled={loading}>
            <Search size={16} />
            {loading ? 'Analyzing...' : 'Identify & Match Parts'}
          </button>
        </div>
      </section>

      {error && (
        <div className="badge badge-warn" style={{ marginBottom: 16 }}>
          {error}
        </div>
      )}

      {!result ? (
        <div className="empty-state">
          <Car size={36} style={{ marginBottom: 10, opacity: 0.6 }} />
          <div style={{ fontWeight: 600, marginBottom: 4 }}>
            Upload a Volkswagen photo or pick a sample above
          </div>
          <div style={{ fontSize: '0.88rem' }}>
            The pipeline runs Stage 1 YOLOv8 cropping, Stage 2 5-Head EfficientNet-B2 inference,
            Grad-CAM++ explainability, and SQLite OEM parts filtering.
          </div>
        </div>
      ) : (
        <>
          <h2 className="section-title">
            <Eye size={18} /> Stage 1 &amp; Stage 3: Visual Localization, OOD Gate &amp; Grad-CAM++
          </h2>
          <div className="grid-3">
            <div className="card">
              <h3>Stage 1 · YOLOv8 Localization</h3>
              <img src={result.stage1.annotated_image} alt="Detection" className="img-frame" />
              <div className="caption">{result.stage1.status_message}</div>
            </div>

            <div className="card">
              <h3>Cropped Input (260×260) &amp; OOD Check</h3>
              <img src={result.stage1.cropped_image} alt="Cropped" className="img-frame" />
              <div className={`badge ${result.stage1.is_ood ? 'badge-warn' : 'badge-ok'}`}>
                {result.stage1.ood_message}
              </div>
            </div>

            <div className="card">
              <h3>
                Stage 3 · Grad-CAM++ ({taxonomy?.head_display_names?.[result.stage3.gradcam_head] || result.stage3.gradcam_head})
              </h3>
              <img src={result.stage3.gradcam_image} alt="Grad-CAM++" className="img-frame" />
              <div className="caption">Highlights automotive landmarks driving the prediction.</div>
            </div>
          </div>

          <h2 className="section-title">
            <Cpu size={18} /> Stage 2: 5-Head Multi-Task Attribute Breakdown (Top-3)
          </h2>
          <div className="grid-5">
            {Object.entries(result.stage2.predictions).map(([head, items]) => (
              <div className="card" key={head}>
                <h3>{taxonomy?.head_display_names?.[head] || head}</h3>
                {items.map((item) => (
                  <div className="pred-row" key={item.key}>
                    <div className="pred-label">
                      <span>{item.label}</span>
                      <strong>{(item.confidence * 100).toFixed(1)}%</strong>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{ width: `${Math.min(100, item.confidence * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            ))}
          </div>

          {result.stage2.ambiguity_warning && (
            <div className="badge badge-warn" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <AlertTriangle size={16} />
              <span>{result.stage2.ambiguity_warning}</span>
            </div>
          )}

          <h2 className="section-title">
            <Wrench size={18} /> Stage 3: Mechanic Confirmation &amp; Compatible Spare Parts
          </h2>
          <div className="card">
            <div className="grid-5" style={{ alignItems: 'end' }}>
              <div className="field">
                <label>Confirmed Model</label>
                <select
                  value={confirmed.model_family}
                  onChange={(e) => handleConfirmChange('model_family', e.target.value)}
                >
                  {(taxonomy?.heads?.model_family || []).map((m) => (
                    <option key={m} value={m}>
                      {formatLabel('model_family', m)}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field">
                <label>Confirmed Generation</label>
                <select
                  value={confirmed.generation}
                  onChange={(e) => handleConfirmChange('generation', e.target.value)}
                >
                  {(taxonomy?.heads?.generation || []).map((g) => (
                    <option key={g} value={g}>
                      {formatLabel('generation', g)}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field">
                <label>Confirmed Body Type</label>
                <select
                  value={confirmed.body_type}
                  onChange={(e) => handleConfirmChange('body_type', e.target.value)}
                >
                  {(taxonomy?.heads?.body_type || []).map((b) => (
                    <option key={b} value={b}>
                      {formatLabel('body_type', b)}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field">
                <label>Confirmed Paint Color</label>
                <select
                  value={confirmed.color}
                  onChange={(e) => handleConfirmChange('color', e.target.value)}
                >
                  {(taxonomy?.heads?.color || []).map((c) => (
                    <option key={c} value={c}>
                      {formatLabel('color', c)}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field">
                <label>Part Category</label>
                <select
                  value={category}
                  onChange={(e) => {
                    const nextCat = e.target.value;
                    setCategory(nextCat);
                    refreshParts(confirmed, nextCat);
                  }}
                >
                  {CATEGORIES.map((c) => (
                    <option key={c} value={c}>
                      {c.replace('_', ' ').toUpperCase()}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                marginTop: 14,
              }}
            >
              <span style={{ fontSize: '0.9rem', fontWeight: 600 }}>
                <CheckCircle2 size={15} style={{ verticalAlign: 'text-bottom', marginRight: 6 }} />
                {catalog ? `Found ${catalog.match_count} compatible SKUs` : 'Loading catalog...'}
              </span>
              <button
                className="btn btn-secondary"
                type="button"
                onClick={() => setShowJson((v) => !v)}
              >
                {showJson ? 'Hide JSON Query' : 'Show JSON Query'}
              </button>
            </div>

            {showJson && catalog && (
              <pre className="json-pre" style={{ marginTop: 10 }}>
                {JSON.stringify(catalog.query, null, 2)}
              </pre>
            )}
          </div>

          {catalog?.parts?.length > 0 && (
            <div className="parts-grid">
              {catalog.parts.map((part) => (
                <div className="part-card" key={part.sku}>
                  <div>
                    <span className="part-cat">{part.category.replace('_', ' ')}</span>
                    <div className="part-name">{part.name}</div>
                    <div className="part-meta">
                      SKU: <code>{part.sku}</code>
                      <br />
                      OEM: <code>{part.oem_code}</code>
                      <br />
                      Fitment: {part.body_type} · {part.color}
                    </div>
                  </div>
                  <div className="part-footer">
                    <span>${Number(part.price_usd).toFixed(2)}</span>
                    <span style={{ color: 'var(--success)', fontSize: '0.82rem' }}>
                      {part.in_stock ? 'In Stock' : 'Backorder'}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}
