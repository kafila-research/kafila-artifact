import {
  useMutation,
  useQuery,
  useQueryClient,
  type QueryClient,
} from "@tanstack/react-query";
import { useEffect } from "react";
import { SessionInfo, type Snapshot } from "@/gotypes";
import {
  cancelPull,
  deleteGroup,
  deleteModel,
  followGroup,
  getCatalogue,
  getGroup,
  getGroups,
  getMachine,
  groupAction,
  joinGroup,
  pullModel,
  refreshMachine,
  startGroup,
  type GroupOp,
} from "@/lib/groups-api";

export const groupKeys = {
  all: ["groups"] as const,
  one: (id: string) => ["groups", id] as const,
};

export function useMachine() {
  return useQuery({
    queryKey: ["machine"],
    queryFn: getMachine,
    staleTime: Infinity,
  });
}

export function useRefreshMachine() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: refreshMachine,
    onSuccess: (data) => queryClient.setQueryData(["machine"], data),
  });
}

export function useGroups() {
  return useQuery({ queryKey: groupKeys.all, queryFn: getGroups });
}

// A snapshot only ever replaces an older one: the stream and a refetch can
// race, and the one the runner wrote later wins.
function withSnapshot(info: SessionInfo | undefined, snapshot: Snapshot) {
  if (!info) return info;
  if (info.snapshot && info.snapshot.seq > snapshot.seq) return info;
  return new SessionInfo({
    ...info,
    live: true,
    snapshot,
    session: { ...info.session, state: snapshot.state },
  });
}

function writeSnapshot(queryClient: QueryClient, id: string, s: Snapshot) {
  queryClient.setQueryData<SessionInfo>(groupKeys.one(id), (old) =>
    withSnapshot(old, s),
  );
  queryClient.setQueryData<SessionInfo[]>(groupKeys.all, (old) =>
    old?.map((g) => (g.session.id === id ? (withSnapshot(g, s) ?? g) : g)),
  );
}

/** One group, kept current while it is live. */
export function useGroup(id: string | undefined) {
  const queryClient = useQueryClient();
  const query = useQuery({
    queryKey: groupKeys.one(id ?? ""),
    queryFn: () => getGroup(id!),
    enabled: !!id,
  });
  const live = query.data?.live ?? false;

  useEffect(() => {
    if (!id || !live) return;
    return followGroup(id, {
      onSnapshot: (s) => writeSnapshot(queryClient, id, s),
      onEvent: () => {
        void queryClient.invalidateQueries({ queryKey: groupKeys.one(id) });
      },
      onEnded: () => {
        void queryClient.invalidateQueries({ queryKey: groupKeys.all });
      },
    });
  }, [id, live, queryClient]);

  return query;
}

export function useStartGroup() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (name: string) => startGroup(name),
    onSuccess: (info) => {
      queryClient.setQueryData(groupKeys.one(info.session.id), info);
      void queryClient.invalidateQueries({ queryKey: groupKeys.all });
    },
  });
}

export function useJoinGroup() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (code: string) => joinGroup(code),
    onSuccess: (info) => {
      queryClient.setQueryData(groupKeys.one(info.session.id), info);
      void queryClient.invalidateQueries({ queryKey: groupKeys.all });
    },
  });
}

export function useGroupAction(id: string) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      op,
      model,
      context,
    }: {
      op: GroupOp;
      model?: string;
      context?: number;
    }) => groupAction(id, op, model, context),
    onSettled: () =>
      queryClient.invalidateQueries({ queryKey: groupKeys.one(id) }),
  });
}

export function useDeleteGroup() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => deleteGroup(id),
    onSuccess: (_, id) => {
      queryClient.removeQueries({ queryKey: groupKeys.one(id) });
      void queryClient.invalidateQueries({ queryKey: groupKeys.all });
      void queryClient.invalidateQueries({ queryKey: ["chats"] });
    },
  });
}

/** The catalogue, polled while a download is under way. */
export function useCatalogue() {
  return useQuery({
    queryKey: ["catalogue"],
    queryFn: getCatalogue,
    refetchInterval: (q) =>
      q.state.data?.some((m) => m.pull && !m.pull.error) ? 1000 : false,
  });
}

export function useModelActions() {
  const queryClient = useQueryClient();
  const settle = () =>
    queryClient.invalidateQueries({ queryKey: ["catalogue"] });
  return {
    pull: useMutation({ mutationFn: pullModel, onSettled: settle }),
    cancel: useMutation({ mutationFn: cancelPull, onSettled: settle }),
    remove: useMutation({ mutationFn: deleteModel, onSettled: settle }),
  };
}
