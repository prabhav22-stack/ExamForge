import { useEffect, useState } from "react";

const reviewedKey = "examforge.72nd.reviewedUnits";
function readReviewed(): string[] {
  try {
    const ids = JSON.parse(localStorage.getItem(reviewedKey) || "[]");
    return Array.isArray(ids) ? ids.filter(id=>typeof id==="string") : [];
  } catch { return []; }
}

export function useReviewList() {
  const [reviewed,setReviewed] = useState<string[]>(readReviewed);
  const [storageIssue,setStorageIssue] = useState(false);
  function toggleReviewed(id:string) {
    const next = reviewed.includes(id) ? reviewed.filter(v=>v!==id) : [...reviewed,id];
    setReviewed(next);
    try {localStorage.setItem(reviewedKey,JSON.stringify(next));setStorageIssue(false);}
    catch {setStorageIssue(true);}
  }
  useEffect(()=>{
    function sync(event: StorageEvent) {
      if (event.key===reviewedKey || event.key===null) setReviewed(readReviewed());
    }
    window.addEventListener("storage",sync);
    return ()=>window.removeEventListener("storage",sync);
  },[]);
  return {reviewed,storageIssue,toggleReviewed};
}
