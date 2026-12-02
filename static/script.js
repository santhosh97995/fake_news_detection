const newsForm = document.getElementById("news-form");
const newsText = document.getElementById("news-text");
const charCount = document.getElementById("char-count");
const predictBtn = document.getElementById("predict-btn");
const clearBtn = document.getElementById("clear-btn");
const loadRealBtn = document.getElementById("load-real-btn");
const loadFakeBtn = document.getElementById("load-fake-btn");

const loadingBox = document.getElementById("loading-box");
const errorBox = document.getElementById("error-box");
const resultBox = document.getElementById("result-box");
const resultBadge = document.getElementById("result-badge");
const resultMessage = document.getElementById("result-message");
const confidenceValue = document.getElementById("confidence-value");
const confidenceBar = document.getElementById("confidence-bar");
const historyList = document.getElementById("history-list");

const SAMPLE_REAL =
    "ISRO Successfully Launches Meteorological Satellite INSAT-3DS. " +
    "The Indian Space Research Organisation successfully placed the INSAT-3DS weather satellite " +
    "into geostationary transfer orbit aboard the GSLV-F14 rocket from Sriharikota on Saturday.";

const SAMPLE_FAKE =
    "BREAKING: Scientists Admit Earth Will Lose Gravity for 7 Seconds Next Tuesday! " +
    "Viral social media posts claim that NASA leaked a secret memo warning that Earth will " +
    "completely lose gravity for seven seconds next Tuesday due to a planetary alignment.";

function updateCharCount() {
    charCount.textContent = `${newsText.value.length} characters`;
}

function hideFeedback() {
    errorBox.classList.add("hidden");
    resultBox.classList.add("hidden");
}

function prependHistoryItem(snippet, prediction, confidence) {
    const emptyMsg = document.getElementById("empty-history");
    if (emptyMsg) emptyMsg.remove();

    const item = document.createElement("div");
    item.className = "history-item";

    const snippetSpan = document.createElement("span");
    snippetSpan.className = "history-snippet";
    snippetSpan.textContent = snippet;

    const metaDiv = document.createElement("div");
    metaDiv.className = "history-meta";

    const badge = document.createElement("span");
    badge.className = `mini-badge ${prediction === "REAL" ? "badge-real" : "badge-fake"}`;
    badge.textContent = prediction;

    const confSpan = document.createElement("span");
    confSpan.className = "history-conf";
    confSpan.textContent = `${confidence}%`;

    metaDiv.appendChild(badge);
    metaDiv.appendChild(confSpan);
    item.appendChild(snippetSpan);
    item.appendChild(metaDiv);

    historyList.prepend(item);
    while (historyList.children.length > 5) {
        historyList.removeChild(historyList.lastChild);
    }
}

newsText.addEventListener("input", updateCharCount);

loadRealBtn.addEventListener("click", () => {
    newsText.value = SAMPLE_REAL;
    updateCharCount();
    hideFeedback();
});

loadFakeBtn.addEventListener("click", () => {
    newsText.value = SAMPLE_FAKE;
    updateCharCount();
    hideFeedback();
});

clearBtn.addEventListener("click", () => {
    newsText.value = "";
    updateCharCount();
    hideFeedback();
    newsText.focus();
});

newsForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    hideFeedback();

    const text = newsText.value.trim();
    if (text.length < 10) {
        errorBox.textContent = "Please enter at least 10 characters of news text.";
        errorBox.classList.remove("hidden");
        return;
    }

    loadingBox.classList.remove("hidden");
    predictBtn.disabled = true;

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ news_text: text }),
        });

        const data = await response.json();
        if (!response.ok) {
            errorBox.textContent = data.error || "Prediction failed. Please try again.";
            errorBox.classList.remove("hidden");
            return;
        }

        const isReal = data.prediction === "REAL";
        resultBox.classList.remove("is-real", "is-fake", "hidden");
        resultBox.classList.add(isReal ? "is-real" : "is-fake");

        resultBadge.textContent = data.prediction;
        resultBadge.className = `result-badge ${isReal ? "real" : "fake"}`;

        resultMessage.textContent = isReal
            ? "This article matches patterns commonly found in verified, factual news reporting."
            : "Warning: This article contains sensationalist or fabricated patterns common in fake news.";

        const conf = data.confidence ?? 0;
        confidenceValue.textContent = `${conf}%`;
        confidenceBar.className = `progress-fill ${isReal ? "real" : "fake"}`;
        confidenceBar.style.width = `${conf}%`;

        prependHistoryItem(data.snippet, data.prediction, conf);
    } catch (err) {
        errorBox.textContent = "Network error: Could not connect to the Flask server.";
        errorBox.classList.remove("hidden");
    } finally {
        loadingBox.classList.add("hidden");
        predictBtn.disabled = false;
    }
});

updateCharCount();
