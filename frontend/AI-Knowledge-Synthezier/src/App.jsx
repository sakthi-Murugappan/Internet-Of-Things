import { useState } from "react";
import { uploadPDF, askQuestion } from "./api";
import ReactMarkdown from "react-markdown";

export default function App() {
  const [file, setFile] = useState(null);
  const [uploadStatus, setUploadStatus] = useState("");
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState(null);
  const [quiz, setQuiz] = useState([]);
  const [loading, setLoading] = useState(false);

  const handleUpload = async () => {
    if (!file) return;

    try {
      setUploadStatus("Uploading...");
      const res = await uploadPDF(file);
      setUploadStatus("Upload successful ✅");
    } catch (err) {
      setUploadStatus(err.message);
    }
  };

  const handleSummarize = async () => {
    setLoading(true);
    setQuiz([]);
    try {
      const res = await fetch("http://localhost:8000/api/ask/summarize", {
        method: "POST"
      });
      const data = await res.json();
      setAnswer({ answer: data.summary });
    } catch (err) {
      setAnswer({ error: err.message });
    } finally {
      setLoading(false);
    }
  };

  const handleQuiz = async () => {
    setLoading(true);
    setAnswer(null);
    try {
      const res = await fetch("http://localhost:8000/api/ask/quiz", {
        method: "POST"
      });
      const data = await res.json();
      setQuiz(data.questions || []);
    } catch (err) {
      setQuiz([]);
      setAnswer({ error: err.message });
    } finally {
      setLoading(false);
    }
  };

  const handleAsk = async () => {
    if (!question) return;

    try {
      setLoading(true);
      const res = await askQuestion(question);
      setAnswer(res);
    } catch (err) {
      setAnswer({ error: err.message });
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-slate-900 to-black text-white">
      <header className="border-b border-slate-800 p-4">
        <h1 className="text-2xl font-semibold text-indigo-400">
          Knowledge Synthesizer
        </h1>
        <p className="text-sm text-slate-400">
          AI-powered document analysis and Q&A
        </p>
      </header>

      <main className="w-full max-w-6xl mx-auto p-6 space-y-8">

        {/* Upload Section */}
        <section className="bg-slate-900 rounded-xl p-6 border border-slate-800">
          <h2 className="text-lg font-medium mb-4 text-indigo-300">
            Upload Document
          </h2>

          <input
            type="file"
            accept=".pdf"
            onChange={(e) => setFile(e.target.files[0])}
            className="mb-4"
          />

          <button
            onClick={handleUpload}
            className="bg-indigo-600 hover:bg-indigo-700 px-4 py-2 rounded-lg"
          >
            Upload
          </button>

          {uploadStatus && (
            <p className="mt-3 text-sm text-slate-300">{uploadStatus}</p>
          )}
        </section>

        {/* Ask Section */}
        <section className="bg-slate-900 rounded-xl p-6 border border-slate-800">
          <h2 className="text-lg font-medium mb-4 text-indigo-300">
            Ask Questions
          </h2>

          <div className="flex gap-4 mb-4">
            <button
              onClick={handleSummarize}
              className="bg-purple-600 hover:bg-purple-700 px-4 py-2 rounded-lg"
            >
              Summarize
            </button>

            <button
              onClick={handleQuiz}
              className="bg-pink-600 hover:bg-pink-700 px-4 py-2 rounded-lg"
            >
              Generate Quiz
            </button>
          </div>

          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask something about the uploaded document..."
            className="w-full bg-slate-800 p-3 rounded-lg mb-4 outline-none"
          />

          <button
            onClick={handleAsk}
            className="bg-indigo-600 hover:bg-indigo-700 px-4 py-2 rounded-lg"
          >
            Ask
          </button>

          {loading && (
            <p className="mt-4 text-indigo-400">Thinking...</p>
          )}

          {answer && !quiz.length && (
            <div className="mt-6 bg-slate-800 p-6 rounded-xl w-full border border-slate-700">
              {answer.error ? (
                <p className="text-red-400">{answer.error}</p>
              ) : (
                <>
                  <h3 className="text-indigo-300 font-medium mb-2">
                    Answer
                  </h3>
                  <div className="prose prose-invert max-w-none">
                    <ReactMarkdown>
                      {answer.answer}
                    </ReactMarkdown>
                  </div>
                </>
              )}
            </div>
          )}

          {quiz.length > 0 && (
            <div className="mt-6">
              <h3 className="text-indigo-300 font-medium mb-4">Quiz Questions</h3>
              {quiz.map((q, index) => (
                <div key={index} className="mb-6 p-4 bg-slate-800 rounded-lg border border-slate-700">
                  <h4 className="font-semibold mb-3 text-white">
                    {index + 1}. {q.question}
                  </h4>

                  {q.options && q.options.map((opt, i) => (
                    <button
                      key={i}
                      className="block w-full text-left p-2 mb-2 bg-slate-700 rounded hover:bg-slate-600 transition"
                    >
                      {opt}
                    </button>
                  ))}

                  {q.answer && (
                    <div className="mt-3 p-2 bg-slate-700 rounded text-sm text-slate-300">
                      <strong>Answer:</strong> {q.answer}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </section>

      </main>
    </div>
  );
}