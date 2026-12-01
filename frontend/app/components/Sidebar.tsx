
"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
    Activity,
    LayoutDashboard,
    Network,
    ScanSearch,
    Shield,
    ShieldCheck,
} from "lucide-react";

const navigation = [
    {
        name: "Overview",
        href: "/",
        icon: LayoutDashboard,
    },
    {
        name: "Threat Detection",
        href: "/threat-detection",
        icon: ScanSearch,
    },
    {
        name: "Network Traffic",
        href: "/network-traffic",
        icon: Network,
    },
];

export default function Sidebar() {
    const pathname = usePathname();

    return (
        <aside className="fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-[#202c40] bg-[#0b1220]">
            <div className="flex h-20 items-center gap-3 border-b border-[#202c40] px-6">
                <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-400/10">
                    <ShieldCheck className="h-6 w-6 text-emerald-400" />
                </div>
                <div>
                    <h1 className="text-xl font-bold tracking-wide text-white">
                        SentinelAI
                    </h1>
                    <p className="text-[10px] uppercase tracking-[2px] text-slate-500">
                        Cybersecurity Intelligence
                    </p>
                </div>
            </div>

            <div className="px-4 pt-8">
                <p className="mb-4 px-3 text-[10px] font-semibold uppercase tracking-[2px] text-slate-500">
                    Main Menu
                </p>

                <nav className="space-y-2">
                    {navigation.map((item) => {
                        const isActive = pathname === item.href;
                        const Icon = item.icon;

                        return (
                            <Link
                                key={item.href}
                                href={item.href}
                                className={`flex items-center gap-3 rounded-xl px-4 py-3 text-sm font-medium transition ${isActive
                                    ? "border border-emerald-400/20 bg-emerald-400/10 text-emerald-400"
                                    : "text-slate-400 hover:bg-white/5 hover:text-white"
                                    }`}
                            >
                                <Icon className="h-5 w-5" />
                                {item.name}
                                {isActive && (
                                    <span className="ml-auto h-2 w-2 rounded-full bg-emerald-400" />
                                )}
                            </Link>
                        );
                    })}
                </nav>
            </div>

            <div className="mt-auto border-t border-[#202c40] p-5">
                <div className="flex items-center gap-3 rounded-xl bg-white/[0.03] p-3">
                    <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-400/10">
                        <Activity className="h-5 w-5 text-emerald-400" />
                    </div>
                    <div>
                        <p className="text-xs font-semibold text-white">
                            SentinelAI System
                        </p>
                        <p className="mt-1 text-[10px] text-emerald-400">
                            Monitoring Platform
                        </p>
                    </div>
                </div>
            </div>
        </aside>
    );
}