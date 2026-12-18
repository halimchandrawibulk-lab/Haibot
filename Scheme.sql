-- Jalankan di Supabase: SQL Editor -> New query -> paste -> Run

create table if not exists public.messages (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  role text not null check (role in ('user', 'assistant')),
  content text not null,
  created_at timestamptz not null default now()
);

create index if not exists messages_user_created_idx
  on public.messages (user_id, created_at desc);

-- Row Level Security: user hanya boleh MEMBACA pesan miliknya sendiri.
-- Tidak ada aturan insert/update/delete: hanya server (service key) yang boleh menulis.
alter table public.messages enable row level security;

create policy "user baca pesan sendiri"
  on public.messages for select
  using (auth.uid() = user_id);
