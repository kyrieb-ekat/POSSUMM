import { useState } from 'react';

function App() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [disambiguationData, setDisambiguationData] = useState(null);
  const [probabilities, setProbabilities] = useState(null);
  const [currentRound, setCurrentRound] = useState(1);
  const classNames = ['Sqr', 'Hsp', 'SG'];
  const maxRounds = 3;
  const confidenceThreshold = 0.8;

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);

    setLoading(true);
    setResult(null);
    setDisambiguationData(null);

    try {
      const response = await fetch("/upload", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();

      setLoading(false);

      if (response.ok) {
        setResult(`Uploaded successfully. Classification: ${data.label}`);

        if (data.confidence < confidenceThreshold) {
          setDisambiguationData({ imagePath: data.image_path });
          setProbabilities(data.probs);
          setCurrentRound(1);
        }
      } else {
        setResult(`Upload failed: ${data.detail}`);
      }
    } catch (err) {
      setLoading(false);
      setResult(`Error: ${err.message}`);
    }
  };

  const handleSelectClass = async (selectedClass) => {
    setLoading(true);

    try {
      const formData = new FormData();
      formData.append("image_path", disambiguationData.imagePath);
      formData.append("selected_class", selectedClass.toString());
      formData.append("current_probs", JSON.stringify(probabilities));
      formData.append("current_round", currentRound.toString());

      const res = await fetch("/disambiguation/update", {
        method: "POST",
        body: formData,
      });

      const data = await res.json();

      if (data.final) {
        setResult(`✅ Classification complete. Final: ${data.final_class_name} (${(data.final_confidence * 100).toFixed(1)}%)`);
        setDisambiguationData(null);
      } else {
        setProbabilities(data.updated_probs);
        setCurrentRound(data.current_round);
      }
    } catch (err) {
      setResult(`Disambiguation error: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <h1>Upload a Manuscript Page</h1>
      <form onSubmit={handleUpload}>
        <input
          type="file"
          onChange={(e) => setFile(e.target.files[0])}
        />
        <button type="submit">Upload</button>
      </form>

      {loading && <p>Uploading...</p>}
      {result && <p>{result}</p>}

      {disambiguationData && (
        <div>
          <h3>Disambiguation Round {currentRound}</h3>
          <ul>
            {classNames.map((name, idx) => (
              <li key={idx}>
                <button onClick={() => handleSelectClass(idx)} disabled={loading}>
                  {name} — {(probabilities[idx] * 100).toFixed(1)}%
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export default App;
