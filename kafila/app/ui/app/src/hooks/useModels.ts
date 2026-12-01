import { useQuery } from "@tanstack/react-query";
import { Model } from "@/gotypes";
import { getModels } from "@/api";
import { useMemo } from "react";

// useModels lists the models on this machine, narrowed to those whose name
// contains searchQuery.
export function useModels(searchQuery = "") {
  const localQuery = useQuery<Model[], Error>({
    queryKey: ["models"],
    queryFn: () => getModels(),
    gcTime: 10 * 60 * 1000,
    retry: 10,
    retryDelay: (attemptIndex) => Math.min(100 * 2 ** attemptIndex, 5000),
    refetchOnWindowFocus: true,
    refetchInterval: 30 * 1000,
    refetchIntervalInBackground: true,
  });

  const models = useMemo(
    () => filterBySearch(localQuery.data || [], searchQuery),
    [localQuery.data, searchQuery],
  );

  return { ...localQuery, data: models };
}

export function useRefetchModels() {
  const { refetch } = useModels();
  return refetch;
}

export function filterBySearch(models: Model[], query: string): Model[] {
  const q = query.trim().toLowerCase();
  if (!q) return models;

  const seen = new Set<string>();
  return models.filter((m) => {
    const name = m.model.toLowerCase();
    if (!name.includes(q) || seen.has(name)) return false;
    seen.add(name);
    return true;
  });
}
