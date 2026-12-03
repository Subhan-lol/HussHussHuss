// The top 10, kept in Firebase Firestore (project husshusshuss-f2329).
//
// This config only says which Firebase project to talk to; it isn't a password.
// What visitors may read and write is set by the rules in firestore.rules.
import { initializeApp } from "https://www.gstatic.com/firebasejs/13.4.0/firebase-app.js";
import {
  getFirestore,
  collection,
  query,
  orderBy,
  limit,
  getDocs,
  addDoc,
  serverTimestamp,
} from "https://www.gstatic.com/firebasejs/13.4.0/firebase-firestore-lite.js";

const firebaseConfig = {
  apiKey: "AIzaSyDPwvuUpn5W_5-5b39kIOO2Yu_DEgal3iM",
  authDomain: "husshusshuss-f2329.firebaseapp.com",
  projectId: "husshusshuss-f2329",
  storageBucket: "husshusshuss-f2329.firebasestorage.app",
  messagingSenderId: "357085188694",
  appId: "1:357085188694:web:e75a6961b05acb6dc5e1f7",
};

export const TOP = 10;

const scores = collection(getFirestore(initializeApp(firebaseConfig)), "scores");

// -> [{id, name, score}], best first
export async function topScores() {
  const snap = await getDocs(query(scores, orderBy("score", "desc"), limit(TOP)));
  return snap.docs.map((d) => ({ id: d.id, name: d.get("name"), score: d.get("score") }));
}

// -> the new entry's id
export async function submitScore(name, score) {
  const ref = await addDoc(scores, { name, score, at: serverTimestamp() });
  return ref.id;
}
