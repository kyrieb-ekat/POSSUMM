// functionality currently absorbed by app.jsx; retain on hand in case later standalone component added
// or we might want to refactor the ui into smaller pieces later for testing.   
import React, { useState } from "react";

type DisambiguationProps = {
  imagePath: string;
  initialProbabilities: Record<string, number>;
  classNames: string[];
  maxRounds: number;
  confidenceThreshold: number;
};

export default function Disambiguation({
  imagePath,
  initialProbabilities,
  classNames,
  maxRounds,
  confidenceThreshold,
}: DisambiguationProps) {
  const [currentRound, setCurrentRound] = useState(1);
  const [probabilities, setProbabilities] = useState(initialProbabilities);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSelectClass(selectedClass: number) {
    setLoading(true);
    setError(null);
    try {
      const formData = new FormData();
      formData.append("image_path", imagePath);
      formData.append("selected_class", selectedClass.toString());
      formData.append("current_probs", JSON.stringify(probabilities));
      formData.append("current_round", currentRound.toString());

      const res = await fetch("/disambiguation/update", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        throw new Error(`Server error: ${res.statusText}`);
      }

      const data = await res.json();

      if (data.final) {
        // Redirect or show final results page
        window.location.href = data.redirect_url;
      } else {
        setProbabilities(data.updated_probs);
        setCurrentRound(data.current_round);
      }
    } catch (e: any) {
      setError(e.message || "Unknown error");
    } finally {
      setLoading(false);
    }
  }

  return (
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
      {loading && <p>Updating...</p>}
      {error && <p style={{ color: "red" }}>{error}</p>}
    </div>
  );
}
