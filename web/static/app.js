const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
const picker = document.getElementById("alphabetPicker");
const letterImage = document.getElementById("letterImage");
const selectedLetter = document.getElementById("selectedLetter");
const selectedHint = document.getElementById("selectedHint");
const previewIndex = document.getElementById("previewIndex");

function chooseLetter(letter) {
  const index = letters.indexOf(letter);
  if (index < 0) return;
  document.querySelectorAll(".letter-button").forEach((button) => {
    const active = button.dataset.letter === letter;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  });
  selectedLetter.textContent = letter;
  selectedHint.textContent = `Alphabet reference for ${letter}`;
  previewIndex.textContent = `${String(index + 1).padStart(2, "0")} / 26`;
  letterImage.src = `/api/signs/${letter}`;
  letterImage.alt = `Sign language alphabet reference for letter ${letter}`;
}

letters.forEach((letter) => {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "letter-button";
  button.textContent = letter;
  button.dataset.letter = letter;
  button.setAttribute("aria-label", `View letter ${letter}`);
  button.setAttribute("aria-pressed", "false");
  button.addEventListener("click", () => chooseLetter(letter));
  picker.appendChild(button);
});
chooseLetter("A");

const indicator = document.getElementById("apiIndicator");
const apiStatus = document.getElementById("apiStatus");
fetch("/api/health")
  .then((response) => {
    if (!response.ok) throw new Error("API unavailable");
    return response.json();
  })
  .then((data) => {
    indicator.classList.add("online");
    apiStatus.textContent = "Project services online";
  })
  .catch(() => {
    indicator.classList.add("offline");
    apiStatus.textContent = "Project status unavailable";
  });

const menuToggle = document.getElementById("menuToggle");
const nav = document.querySelector(".desktop-nav");
menuToggle.addEventListener("click", () => {
  const isOpen = nav.classList.toggle("open");
  menuToggle.setAttribute("aria-expanded", String(isOpen));
});
nav.querySelectorAll("a").forEach((link) => link.addEventListener("click", () => {
  nav.classList.remove("open");
  menuToggle.setAttribute("aria-expanded", "false");
}));
