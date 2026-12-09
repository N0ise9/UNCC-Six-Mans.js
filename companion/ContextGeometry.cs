using System;
using System.Globalization;
using System.Linq;
using Json = System.Collections.Generic.Dictionary<string,object>;

namespace NormCompanion
{
    internal static class ContextGeometry
    {
        internal static string WalkthroughAccount(string primary)
        {
            string[] parts=(primary ?? "").Split('|');
            if (parts.Length!=3 || parts[2]!="0" || parts[1].Length==0 || parts[1].All(c=>c=='0')) return null;
            string platform=parts[0],id=parts[1];
            if (platform=="Epic")
                return id.Length==32 && id.All(Uri.IsHexDigit) ? "Epic|"+id.ToLowerInvariant()+"|0" : null;
            if (platform=="Steam")
                return id.Length==17 && id.All(c=>c>='0' && c<='9') ? primary : null;
            if (platform=="XboxOne") platform="Xbox";
            if (platform=="PS4" || platform=="PS5") platform="PSN";
            if (platform!="Xbox" && platform!="PSN" && platform!="Switch" && platform!="PsyNet" && platform!="QQ") return null;
            ulong number;
            return id.Length<=20 && id.All(c=>c>='0' && c<='9') && UInt64.TryParse(id,NumberStyles.None,CultureInfo.InvariantCulture,out number) && number>0
                ? platform+"|"+number.ToString(CultureInfo.InvariantCulture)+"|0" : null;
        }
        internal static string WalkthroughTag(string capture,string account)
        {
            Guid id;
            return account!=null && Guid.TryParseExact(capture,"D",out id) && id!=Guid.Empty
                ? SeriesScope.Digest("norm-walkthrough-player-v1",id.ToString("D"),account) : null;
        }
        internal static Json Position(object raw) { return Vector(raw,30000,false); }
        private static Json Vector(object raw,double limit,bool rotation)
        {
            var source = raw as Json;
            if (source == null) return null;
            var result = new Json();
            foreach (var axis in rotation ? new[]{"X","Y","Z","W"} : new[]{"X","Y","Z"})
            {
                object n;
                if (!source.TryGetValue(axis,out n)) return null;
                if (!(n is int || n is long || n is double || n is decimal)) return null;
                double x = Convert.ToDouble(n,CultureInfo.InvariantCulture);
                if (Double.IsNaN(x) || Math.Abs(x)>limit) return null;
                result[axis] = n;
            }
            return result;
        }
        internal static Json Car(Json raw)
        {
            var result=new Json();
            if (raw==null) return result;
            foreach (string field in new[]{"Score","Goals","Shots","Saves","Assists","Touches","CarTouches","Demos",
                "Throttle","Steer","CameraPitch","CameraYaw","Boost","Speed"})
            {
                object v;
                if (!raw.TryGetValue(field,out v) || !(v is int || v is long || v is double || v is decimal)) continue;
                double n=Convert.ToDouble(v,CultureInfo.InvariantCulture);
                bool control=field=="Throttle" || field=="Steer" || field=="CameraPitch" || field=="CameraYaw";
                bool integral=field!="Boost" && field!="Speed";
                double max=control ? 255 : field=="Boost" ? 100 : field=="Speed" ? 1000 : 10000000;
                if (n>=0 && n<=max && (!integral || n==Math.Truncate(n))) result[field]=v;
            }
            foreach (string field in new[]{"Jump","DoubleJump","Dodge","bHasCar","bDemolished","bSupersonic","bOnGround",
                "bOnWall","bBoosting","bPowersliding"})
            {
                object v;
                if (raw.TryGetValue(field,out v) && v is bool) result[field]=v;
            }
            foreach (string field in new[]{"Velocity","AngularVelocity","DodgeImpulse","DodgeTorque","Rotation"})
            {
                object v;
                if (!raw.TryGetValue(field,out v)) continue;
                bool rotation=field=="Rotation";
                var vector=Vector(v,rotation ? 1 : 1000000,rotation);
                if (vector!=null) result[field]=vector;
            }
            return result;
        }
        internal static Json ObservedCar(object value,bool other)
        {
            var raw=value as Json;
            if (raw==null) return null;
            var position=Position(raw) ?? new Json();
            object v;
            if (raw.TryGetValue("car",out v))
            {
                var car=Car(v as Json);
                if (car.Count>0) position["car"]=car;
            }
            if (position.Count==0) return null;
            if (other && raw.TryGetValue("slot",out v) && v is int && (int)v>=0 && (int)v<8)
            {
                position["slot"]=v;
                if (raw.TryGetValue("walkthroughTag",out v))
                {
                    var tag=v as string;
                    if (tag!=null && tag.Length==64 && tag.All(c=>c>='0' && c<='9' || c>='a' && c<='f'))
                        position["walkthroughTag"]=tag;
                }
            }
            return position;
        }
    }
}
