import Reviewbox from "./reviewbox";
import StarRating from "./StarRating";
import { useState, useEffect, useMemo } from "react";

function Moviedetail({ movie, onBack, session }) {
  const [loading, setLoading] = useState(false);
  const [allReviews, setAllReviews] = useState([]);
  const [reviewsLoading, setReviewsLoading] = useState(true);
  const [aspectAverages, setAspectAverages] = useState(null);
  const [aspectsLoading, setAspectsLoading] = useState(true);
  const [offset, setOffset] = useState(0);
  const [hasMore, setHasMore] = useState(true);
  const [animateBars, setAnimateBars] = useState(false);
  const [alertMessage, setAlertMessage] = useState("");

  const user = session?.user;
  // Use metadata full_name or first_name, otherwise fallback to email
  const firstName = user?.user_metadata?.full_name || user?.user_metadata?.first_name || user?.email?.split('@')[0] || "User";

  const posterUrl = movie.poster_path
    ? `https://image.tmdb.org/t/p/w500${movie.poster_path}`
    : null;

  // Initial fetch for reviews AND overall aspects
  useEffect(() => {
    setAllReviews([]);
    setOffset(0);
    setHasMore(true);
    fetchReviews(0, true);
    fetchAspects();
  }, [movie.id]);

  const fetchAspects = async () => {
    setAspectsLoading(true);
    setAnimateBars(false); // Reset animation state
    try {
      const res = await fetch(`http://127.0.0.1:8000/movie-aspects/${movie.id}`);
      const data = await res.json();
      setAspectAverages(data);
      // Small delay to ensure DOM is ready for transition
      setTimeout(() => setAnimateBars(true), 100);
    } catch (err) {
      console.error(err);
    } finally {
      setAspectsLoading(false);
    }
  };

  const fetchReviews = async (currentOffset, isInitial = false) => {
    try {
      if (isInitial) setReviewsLoading(true);
      const limit = 5;
      const response = await fetch(`http://127.0.0.1:8000/movie-reviews/${movie.id}?limit=${limit}&offset=${currentOffset}`);
      const data = await response.json();

      if (isInitial) {
        setAllReviews(data);
      } else {
        setAllReviews(prev => [...prev, ...data]);
      }

      if (data.length < limit) {
        setHasMore(false);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setReviewsLoading(false);
    }
  };

  const loadMore = () => {
    const nextOffset = offset + 5;
    setOffset(nextOffset);
    fetchReviews(nextOffset);
  };

  // We no longer calculate averages locally; we fetch them from the backend

  // Handle Review Submission
  const urlPattern =
    /(?:https?:\/\/|ftp:\/\/|www\.|\b[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.(?:com|org|net|edu|gov|mil|int|io|co|in|uk|de|fr|au|ca|nz|info|biz|me|tv|app|dev|xyz|site|online|store|blog|tech|cloud|ai|ly|cc|tk)(?:\/[^\s]*)?)/i;

  const handleAnalyze = async (text) => {
    if (!text) return false;

    if (urlPattern.test(text)) {
      setAlertMessage("⚠️ Links and websites are not allowed in reviews.");
      setTimeout(() => setAlertMessage(""), 5000);
      return false;
    }

    setLoading(true);

    try {
      const response = await fetch("http://127.0.0.1:8000/analyze-review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          movie_id: movie.id,
          review: text,
          user_id: user?.id,
          user_name: firstName
        })
      });

      const data = await response.json();
      setLoading(false);

      if (data.has_url || data.error === "Links Not Allowed") {
        setAlertMessage(data.message || "⚠️ Links and websites are not allowed in reviews.");
        setTimeout(() => setAlertMessage(""), 5000);
        return false;
      }

      if (data.is_meaningless || data.error === "Meaningless Review") {
        setAlertMessage(data.message || "⚠️ This review is invalid or meaningless.");
        setTimeout(() => setAlertMessage(""), 5000);
        return false; // Don't clear input, let user fix it
      }

      if (data.is_abusive || data.error === "Inappropriate Review") {
        setAlertMessage(data.message || "⚠️ This review contains inappropriate language.");
        setTimeout(() => setAlertMessage(""), 5000);
        return false;
      }

      if (data.is_spam) {
        setAlertMessage(data.message || "⚠️ This review was flagged as spam and will not affect ratings.");
        setTimeout(() => setAlertMessage(""), 5000);
        return true;
      }

      // Add to local state immediately for instant feedback
      const newReview = {
        id: data.review_id,
        text: text,
        rating: data.rating,
        sentiment: data.sentiment,
        aspects: data.aspects,
        user_name: firstName,
        created_at: new Date().toISOString()
      };

      setAllReviews(prev => [newReview, ...prev]);
      // Update offset if we added one locally
      setOffset(prev => prev + 1);

      // Refresh overall aspects
      fetchAspects();

      return true; // Indicate success for clearing input
    } catch (error) {
      console.error(error);
      return false;
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ padding: "40px", position: "relative" }}>
      {alertMessage && (
        <div style={{
          position: "fixed",
          top: "20px",
          left: "50%",
          transform: "translateX(-50%)",
          backgroundColor: "#fef2f2",
          color: "#991b1b",
          padding: "12px 24px",
          borderRadius: "8px",
          border: "1px solid #fee2e2",
          boxShadow: "0 4px 6px -1px rgb(0 0 0 / 0.1)",
          zIndex: 1000,
          display: "flex",
          alignItems: "center",
          gap: "10px",
          animation: "slideDown 0.3s ease-out"
        }}>
          {alertMessage}
          <button
            onClick={() => setAlertMessage("")}
            style={{ background: "none", border: "none", cursor: "pointer", color: "#991b1b", fontWeight: "bold" }}
          >
            ✕
          </button>
        </div>
      )}
      <div style={{ display: "flex", gap: "30px" }}>
        {posterUrl && (
          <img
            src={posterUrl}
            alt={movie.title}
            style={{ width: "300px", borderRadius: "8px" }}
          />
        )}

        <div>
          <h2>{movie.title}</h2>
          <p><strong>Release Date:</strong> {movie.release_date}</p>
          <p style={{ marginTop: "10px", maxWidth: "600px" }}>
            {movie.overview || "No overview available."}
          </p>

          {/* ⭐ Average Rating */}
          {movie.avg_rating !== null && (
            <div style={{ marginTop: "15px", display: "flex", gap: "12px", alignItems: "center" }}>
              <StarRating rating={parseFloat(movie.avg_rating)} size={24} />
              <span style={{ fontWeight: "600" }}>
                {parseFloat(movie.avg_rating).toFixed(1)}
              </span>
            </div>
          )}

          <div className="aspect-bars-grid">
            {aspectsLoading ? (
              <span style={{ color: "#9ca3af" }}>Loading overall analysis...</span>
            ) : (
              aspectAverages &&
              Object.entries(aspectAverages).map(([key, value]) => {
                const percentage = (value / 5) * 100;
                return (
                  <div key={key} className="aspect-bar-row">
                    <div className="aspect-bar-header">
                      <span className="aspect-bar-label">{key}</span>
                      <span className="aspect-bar-value">{value.toFixed(1)} / 5.0</span>
                    </div>
                    <div className="aspect-bar-container">
                      <div
                        className="aspect-bar-fill"
                        style={{
                          width: animateBars ? `${percentage}%` : '0%',
                          backgroundSize: `${(100 / percentage) * 100}% 100%`
                        }}
                      />
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>
      </div>

      <div style={{ marginTop: "40px", display: "flex", flexDirection: "column", gap: "40px" }}>
        {/* Review Input */}
        <div>
          <h3 style={{ marginBottom: "15px" }}>Write your review</h3>
          <Reviewbox
            onAnalyze={handleAnalyze}
            onValidationError={(msg) => {
              setAlertMessage(msg);
              setTimeout(() => setAlertMessage(""), 5000);
            }}
          />
          {loading && <p style={{ color: "#3b82f6", marginTop: "10px" }}>Submitting your review...</p>}
        </div>

        {/* User Reviews List */}
        <div>
          <h3 style={{ marginBottom: "20px" }}>Recent Reviews</h3>
          <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
            {allReviews.map((rev) => (
              <div key={rev.id} className="user-review-card">
                <div className="review-user-info">
                  <div className="review-avatar">
                    {rev.user_name.charAt(0).toUpperCase()}
                  </div>
                  <span className="review-username">{rev.user_name}</span>
                </div>
                <div className="review-content">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
                    <StarRating rating={rev.rating} size={16} />
                    <span style={{ fontSize: "12px", color: "#64748b" }}>
                      {new Date(rev.created_at).toLocaleDateString()}
                    </span>
                  </div>
                  <p className="review-text-display">{rev.text}</p>
                </div>
              </div>
            ))}
            {allReviews.length === 0 && !reviewsLoading && (
              <p style={{ color: "#64748b", fontStyle: "italic" }}>No reviews yet. Be the first to analyze!</p>
            )}

            {hasMore && allReviews.length >= 5 && (
              <button
                onClick={loadMore}
                className="secondary-btn-full"
                style={{ marginTop: "10px", width: "auto", alignSelf: "center" }}
              >
                Load More Reviews
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export default Moviedetail;